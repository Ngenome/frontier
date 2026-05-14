"""Generate + evaluate the v19 unified model (v18b architecture retrained
on the enlarged clean corpus).

Reuses gen_v18b.generate() — the autoregressive loop is identical, only
the checkpoint differs. The key v19 question: did 4x the data stop the
text head from memorizing? Compare turn-pattern agreement WITH text
feedback vs WITHOUT ("notext"):
  - if v19 still degrades only with text feedback on, the wall persists
  - if v19 holds up with text feedback on, data scale fixed it

The held-out data is a SEPARATE dir synthesized from DailyDialog's
`validation` split — the model never saw it (the train buffer ate the
entire train-split corpus, so there's no in-dir holdout left).

Usage:
  python gen_v19.py [out_dir] [notext] [heldout_dir]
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
import text_tokenizer as ttk

CKPT = "checkpoints/dmel_lm_v19/ckpt.pt"


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v19/audio"
    os.makedirs(out_dir, exist_ok=True)
    text_feedback = "notext" not in sys.argv
    heldout_dir = "data/synth_dialogue_heldout"
    for a in sys.argv[1:]:
        if a not in ("notext",) and a != out_dir and os.path.isdir(a):
            heldout_dir = a

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v18b(dim=cfg["dim"], n_layers=cfg["n_layers"],
                        n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # Held-out window: from a SEPARATE dir (DailyDialog validation split).
    # The whole dir is unseen, so just take the first turn-balanced window.
    it = dialogue_text_iterator(data_dir=heldout_dir, window_frames=cfg["window"],
                                device=device, dmel_cfg=dmel_cfg)
    user_codes = asst_gt = asst_text_gt = None
    for i, (u, a, c, txt) in enumerate(it):
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            user_codes, asst_gt, asst_text_gt = u, a, txt
            break
        if i > 300:
            user_codes, asst_gt, asst_text_gt = u, a, txt
            break
    if user_codes is None:
        print(f"[gen-v19] no held-out window in {heldout_dir}", flush=True)
        return
    print(f"[gen-v19] held-out window from {heldout_dir}", flush=True)

    print(f"[gen-v19] generating {user_codes.shape[0]} frames  "
          f"text_feedback={text_feedback}", flush=True)
    asst_codes, asst_cont, asst_text, text_out = generate(
        model, cfg, user_codes, device=device, text_feedback=text_feedback)

    gt_sp = asst_gt.float().mean(-1) > 25
    gen_sp = asst_codes.float().mean(-1) > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    gen_text_str = ttk.decode([t for t in text_out if t != ttk.PAD])
    print(f"[gen-v19] turn-pattern agreement: {agree*100:.0f}%", flush=True)
    print(f"[gen-v19] generated inner-monologue text: {gen_text_str[:120]!r}", flush=True)

    def decode_cont(cont):
        ln = normed_to_hifigan_ln(cont.float(), dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    def decode_codes(codes):
        from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
        ln = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    user_wav = decode_codes(user_codes)
    asst_wav = decode_cont(asst_cont)
    m = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :m] + asst_wav[..., :m]
    tag = "" if text_feedback else "_notext"
    torchaudio.save(os.path.join(out_dir, f"user{tag}.wav"), user_wav, 16000)
    torchaudio.save(os.path.join(out_dir, f"assistant{tag}.wav"), asst_wav, 16000)
    torchaudio.save(os.path.join(out_dir, f"mixed{tag}.wav"), mixed, 16000)
    print(f"[gen-v19] saved user/assistant/mixed{tag}.wav in {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
