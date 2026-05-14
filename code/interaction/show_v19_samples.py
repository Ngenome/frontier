"""Dump v19 samples for human inspection — generated inner-monologue text
side-by-side with ground truth, plus decoded audio per held-out window.

Usage:
  python show_v19_samples.py [out_dir] [n_windows]
"""
import os
import sys

import torch
import torchaudio

from train_dmel_lm_v18b import DMelLM_v18b
from data_dialogue_text import dialogue_text_iterator
from dmel import DMelConfig
from hifigan_ceiling import load_hifigan
from gen_v17 import normed_to_hifigan_ln
from gen_v18b import generate
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
import text_tokenizer as ttk

CKPT = "checkpoints/dmel_lm_v19/ckpt.pt"
HELDOUT = "data/synth_dialogue_heldout"


@torch.no_grad()
def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v19/samples"
    n_windows = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v18b(dim=cfg["dim"], n_layers=cfg["n_layers"],
                        n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    def decode_cont(cont):
        ln = normed_to_hifigan_ln(cont.float(), dmel_cfg)
        w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    def decode_codes(codes):
        ln = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    picked = 0
    for u, a, c, txt in dialogue_text_iterator(data_dir=HELDOUT,
                                               window_frames=cfg["window"],
                                               device=device, dmel_cfg=dmel_cfg):
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if not (0.25 < a_act < 0.75 and 0.25 < b_act < 0.75):
            continue
        asst_codes, asst_cont, asst_text, text_out = generate(
            model, cfg, u, device=device, text_feedback=True)

        gt_text = ttk.decode([t for t in txt.tolist() if t != ttk.PAD])
        gen_text = ttk.decode([t for t in text_out if t != ttk.PAD])
        gt_sp = a.float().mean(-1) > 25
        gen_sp = asst_codes.float().mean(-1) > 25
        agree = (gt_sp == gen_sp).float().mean().item()

        user_wav = decode_codes(u)
        asst_wav = decode_cont(asst_cont)
        m = min(user_wav.shape[-1], asst_wav.shape[-1])
        mixed = user_wav[..., :m] + asst_wav[..., :m]
        torchaudio.save(os.path.join(out_dir, f"win{picked}_mixed.wav"), mixed, 16000)
        torchaudio.save(os.path.join(out_dir, f"win{picked}_assistant.wav"), asst_wav, 16000)

        print(f"--- window {picked}  (turn agreement {agree*100:.0f}%) ---", flush=True)
        print(f"  GROUND TRUTH text the assistant should say: {gt_text!r}", flush=True)
        print(f"  v19 GENERATED inner-monologue text:         {gen_text!r}", flush=True)
        picked += 1
        if picked >= n_windows:
            break
    print(f"\n[show-v19] saved {picked} windows (mixed + assistant wav) to {out_dir}/",
          flush=True)


if __name__ == "__main__":
    main()
