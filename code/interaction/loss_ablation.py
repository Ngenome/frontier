"""Measure v18's training loss with codes_a vs zeroed codes_a on heldout
windows. If losses are similar, the model literally doesn't use codes_a
to predict the next frame.

Loss comparison is the loss-level mirror of the generation-time zero-user
ablation. Both should agree.
"""
import os, sys, glob
import numpy as np
import torch

from train_v17_text import V17TextLM
from data_dialogue_text import dialogue_text_iterator
from dmel import DMelConfig

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/v18_text_warm_r17/ckpt.pt"
N_BATCHES = int(sys.argv[2]) if len(sys.argv) > 2 else 16
BATCH = 32

device = "cuda"
torch.manual_seed(0)
ck = torch.load(CKPT, map_location=device, weights_only=False)
cfg = ck["cfg"]
dmel_cfg = DMelConfig(**ck["dmel_cfg"])
W = cfg["window"]
model = V17TextLM(dim=cfg["dim"], n_layers=cfg["n_layers"],
                  n_heads=cfg["n_heads"], n_text=cfg["n_text"],
                  max_seq=W).to(device).bfloat16()
model.load_state_dict(ck["model"])
model.eval()

# Pull heldout windows
print(f"[loss_ablation] pulling {N_BATCHES * BATCH} heldout windows...", flush=True)
ua, aa, tt = [], [], []
it = dialogue_text_iterator(window_frames=W, device=device, dmel_cfg=dmel_cfg,
                            data_dir="data/synth_dialogue_heldout")
for u, a, _c, t in it:
    ua.append(u.to(torch.uint8).cpu())
    aa.append(a.to(torch.uint8).cpu())
    tt.append(t.to(torch.uint8).cpu())
    if len(ua) >= N_BATCHES * BATCH:
        break
ua, aa, tt = torch.stack(ua), torch.stack(aa), torch.stack(tt)
print(f"[loss_ablation] got {ua.size(0)} windows", flush=True)

@torch.no_grad()
def batch_loss(u_zero=False):
    aud_losses, txt_losses = [], []
    for i in range(N_BATCHES):
        u = ua[i*BATCH:(i+1)*BATCH].to(device).long()
        a = aa[i*BATCH:(i+1)*BATCH].to(device).long()
        t = tt[i*BATCH:(i+1)*BATCH].to(device).long()
        if u_zero:
            u = torch.zeros_like(u)
        _, aud, txt = model.losses(u, a, t, text_w=0.5)
        aud_losses.append(aud.item())
        txt_losses.append(txt.item())
    return sum(aud_losses)/len(aud_losses), sum(txt_losses)/len(txt_losses)

print("[loss_ablation] computing normal-codes_a loss...", flush=True)
a_normal, t_normal = batch_loss(u_zero=False)
print("[loss_ablation] computing zeroed-codes_a loss...", flush=True)
a_zero, t_zero = batch_loss(u_zero=True)

print(f"\n  audio loss  normal:  {a_normal:.4f}")
print(f"  audio loss  zeroed:  {a_zero:.4f}")
print(f"  audio loss  delta:   {a_zero - a_normal:+.4f}")
print(f"  text  loss  normal:  {t_normal:.4f}")
print(f"  text  loss  zeroed:  {t_zero:.4f}")
print(f"  text  loss  delta:   {t_zero - t_normal:+.4f}")
print(f"\n  if delta ≈ 0  → model ignores codes_a even during loss")
print(f"  if delta > 0  → model uses codes_a (zero is worse)")
