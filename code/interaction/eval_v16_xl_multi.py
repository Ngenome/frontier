"""Multi-window v16_xl eval — gets a real turn-agreement number instead
of the n=1 from gen_v16xl.py. Mirrors eval_v19_multi.py but for v16's
dual-stream audio-only architecture.

Usage:
  python eval_v16_xl_multi.py [n_windows]
"""
import sys

import torch
import torch.nn.functional as F

from train_dmel_lm_v16 import DMelLM_v15
from data_dialogue import dialogue_iterator
from dmel import DMelConfig

DEFAULT_CKPT = "checkpoints/dmel_lm_v16_xl/ckpt.pt"
HELDOUT = "data/synth_dialogue_heldout"


@torch.no_grad()
def generate_full(model, W, codes_a, temperature=0.8, device="cuda"):
    T, C = codes_a.shape
    codes_b = torch.zeros_like(codes_a)
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        logits = model(codes_a[lo:t+1].unsqueeze(0), codes_b[lo:t+1].unsqueeze(0))
        probs = F.softmax(logits[0, -1].float() / temperature, dim=-1)
        codes_b[t+1] = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return codes_b


@torch.no_grad()
def main():
    device = "cuda"
    # Fix seed for reproducible eval (multinomial sampling otherwise gives
    # ~1-3 point variance per run on the same ckpt — cycle 238 finding).
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    n_windows = 24
    ckpt = DEFAULT_CKPT
    for a in sys.argv[1:]:
        if a.endswith(".pt"):
            ckpt = a
        elif a.isdigit():
            n_windows = int(a)
    print(f"[eval-v16] ckpt={ckpt}  n_windows={n_windows}", flush=True)

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    W = cfg["window"]
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=W).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()

    # Collect turn-balanced held-out windows.
    windows = []
    for a, b in dialogue_iterator(data_dir=HELDOUT, window_frames=W,
                                  device=device, dmel_cfg=dmel_cfg):
        a_act = (a.float().mean(-1) > 25).float().mean().item()
        b_act = (b.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            windows.append((a, b))
        if len(windows) >= n_windows:
            break
    print(f"[eval-v16_xl] {len(windows)} turn-balanced held-out windows", flush=True)

    agrees = []
    b_actives = []
    for a, b in windows:
        gen_b = generate_full(model, W, a, device=device)
        gt_sp = b.float().mean(-1) > 25
        gen_sp = gen_b.float().mean(-1) > 25
        agrees.append((gt_sp == gen_sp).float().mean().item())
        b_actives.append(gen_sp.float().mean().item())
    t = torch.tensor(agrees)
    ba = torch.tensor(b_actives)
    print(f"[eval-v16_xl] turn agreement: mean={t.mean()*100:.1f}%  "
          f"min={t.min()*100:.1f}%  max={t.max()*100:.1f}%  (n={len(agrees)})",
          flush=True)
    print(f"[eval-v16_xl] generated assistant active: mean={ba.mean()*100:.1f}%  "
          f"(GT was ~50% by selection)", flush=True)


if __name__ == "__main__":
    main()
