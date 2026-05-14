"""Multi-window v19 eval — firms up the n=1 gen_v19 result.

Runs autoregressive generation over many held-out windows (DailyDialog
validation split) and reports mean turn-pattern agreement, both with and
without text feedback. The single-window gen_v19 showed 100%/100%; this
checks that holds across a population, not one lucky window.

Usage:
  python eval_v19_multi.py [heldout_dir] [n_windows]
"""
import sys

import torch

from train_dmel_lm_v18b import DMelLM_v18b
from data_dialogue_text import dialogue_text_iterator
from dmel import DMelConfig
from gen_v18b import generate

CKPT = "checkpoints/dmel_lm_v19/ckpt.pt"


@torch.no_grad()
def main():
    device = "cuda"
    heldout_dir = sys.argv[1] if len(sys.argv) > 1 else "data/synth_dialogue_heldout"
    n_windows = int(sys.argv[2]) if len(sys.argv) > 2 else 24

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v18b(dim=cfg["dim"], n_layers=cfg["n_layers"],
                        n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()

    # Collect turn-balanced held-out windows.
    windows = []
    for u, a, c, txt in dialogue_text_iterator(data_dir=heldout_dir,
                                               window_frames=cfg["window"],
                                               device=device, dmel_cfg=dmel_cfg):
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            windows.append((u, a))
        if len(windows) >= n_windows:
            break
    print(f"[eval-v19] {len(windows)} turn-balanced held-out windows", flush=True)

    for tf in (True, False):
        agrees = []
        for u, a in windows:
            asst_codes, _, _, _ = generate(model, cfg, u, device=device,
                                           text_feedback=tf)
            gt_sp = a.float().mean(-1) > 25
            gen_sp = asst_codes.float().mean(-1) > 25
            agrees.append((gt_sp == gen_sp).float().mean().item())
        t = torch.tensor(agrees)
        label = "ON " if tf else "OFF"
        print(f"[eval-v19] text feedback {label}: turn agreement "
              f"mean={t.mean()*100:.1f}%  min={t.min()*100:.1f}%  "
              f"max={t.max()*100:.1f}%  (n={len(agrees)})", flush=True)


if __name__ == "__main__":
    main()
