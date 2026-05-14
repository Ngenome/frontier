"""Dump multiple v20 samples for human inspection — several held-out
windows, each decoded to audio, with the generated inner-monologue text.

One eval window isn't enough to judge a model by ear; this generates N
distinct held-out windows so the audio can be assessed across examples.

Usage:
  python show_v20_samples.py [stage] [n_windows] [sum|learned]
"""
import os
import sys

import torch
import torchaudio

from train_dmel_lm_v20 import DMelLM_v20
from data_dialogue_text_bpe import dialogue_text_bpe_iterator, get_tokenizer
from dmel import DMelConfig
from hifigan_ceiling import load_hifigan
from gen_v17 import normed_to_hifigan_ln
from gen_v20 import generate
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel

HELDOUT = "data/synth_dialogue_heldout"


@torch.no_grad()
def main():
    device = "cuda"
    stage = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    n_windows = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    fusion = sys.argv[3] if len(sys.argv) > 3 else "sum"

    ckpt_dir = "checkpoints/dmel_lm_v20_learned" if fusion == "learned" \
        else "checkpoints/dmel_lm_v20"
    out_dir = f"{ckpt_dir}/samples_stage{stage}"
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load(f"{ckpt_dir}/ckpt_stage{stage}.pt", map_location=device,
                    weights_only=False)
    cfg = ck["cfg"]
    window = cfg["window"]
    fusion = ck.get("fusion", "sum")
    pad_id = ck["text_pad_id"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    tok, _ = get_tokenizer()

    model = DMelLM_v20(text_pad_id=pad_id, fusion=fusion).to(device).bfloat16()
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

    print(f"[show-v20] stage {stage}, fusion={fusion}, {n_windows} windows",
          flush=True)
    picked = 0
    for u, a, c, txt in dialogue_text_bpe_iterator(
            data_dir=HELDOUT, window_frames=window, device=device,
            dmel_cfg=dmel_cfg):
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if not (0.25 < a_act < 0.75 and 0.25 < b_act < 0.75):
            continue
        asst_codes, asst_cont, asst_text, text_out = generate(
            model, window, u, pad_id, device=device, text_feedback=True)
        gt_sp = a.float().mean(-1) > 25
        gen_sp = asst_codes.float().mean(-1) > 25
        agree = (gt_sp == gen_sp).float().mean().item()
        gen_text = tok.decode([t for t in text_out if t != pad_id]) or "(none)"

        user_wav = decode_codes(u)
        asst_wav = decode_cont(asst_cont)
        m = min(user_wav.shape[-1], asst_wav.shape[-1])
        mixed = user_wav[..., :m] + asst_wav[..., :m]
        torchaudio.save(os.path.join(out_dir, f"win{picked}_mixed.wav"), mixed, 16000)
        torchaudio.save(os.path.join(out_dir, f"win{picked}_assistant.wav"),
                        asst_wav, 16000)
        print(f"--- window {picked}  (turn agreement {agree*100:.0f}%) ---",
              flush=True)
        print(f"  generated text: {gen_text[:90]!r}", flush=True)
        picked += 1
        if picked >= n_windows:
            break
    print(f"\n[show-v20] saved {picked} windows (mixed + assistant) to {out_dir}/",
          flush=True)


if __name__ == "__main__":
    main()
