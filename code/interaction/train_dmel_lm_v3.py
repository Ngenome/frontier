"""Train dMel-LM v3 with HiFi-GAN-compatible mel-spec frontend.

Differences from v2:
  - DMelConfig.hifigan_compatible(): hop=256, win=1024, power=1, slaney
    norm + scale.
  - At hop=256, 1 second = 62.5 frames (vs 100 frames at hop=160).
  - For comparable token budget per step, we use window=160 frames
    (= 2.56 s @ hop=256, matching v2's 2.56 s @ hop=160).

Goal: enable native HiFi-GAN decoding of model output with NO frame
interpolation step. This isolates "what does the model actually sound
like with a real vocoder?" with zero pipeline lossiness.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMelConfig
from train_dmel_lm import DMelLM, fill_buffer, loss_fn  # reuse model + loss


@dataclass
class TrainV3Config:
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    window: int = 160         # 2.56s at hop=256
    batch_size: int = 16
    n_buffer: int = 4096
    n_steps: int = 10000
    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    log_every: int = 200
    ckpt_dir: str = "checkpoints/dmel_lm_v3"


def fill_buffer_with_cfg(n_buffer, window, device, dmel_cfg):
    """Like fill_buffer but with a configurable DMelConfig (passed through)."""
    print(f"[train-v3] filling buffer of {n_buffer} windows "
          f"(hop={dmel_cfg.hop_length}, window={window} frames "
          f"= {window * dmel_cfg.hop_length / dmel_cfg.sample_rate:.2f}s)...",
          flush=True)
    t0 = time.time()
    it = dmel_iterator(window_frames=window, device=device,
                       dmel_cfg=dmel_cfg, data_cfg=LibriTTSConfig())
    buf = []
    for i, codes in enumerate(it):
        buf.append(codes.cpu())
        if len(buf) >= n_buffer:
            break
        if (i + 1) % 256 == 0:
            print(f"[train-v3]   {i+1}/{n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    buf = torch.stack(buf, dim=0)
    print(f"[train-v3] buffer filled: {tuple(buf.shape)} in {time.time()-t0:.1f}s",
          flush=True)
    return buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV3Config()
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])

    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[train-v3] device={device} cfg={cfg}", flush=True)
    print(f"[train-v3] dmel_cfg={dmel_cfg}", flush=True)
    torch.manual_seed(0)

    # 1. Buffer
    buf = fill_buffer_with_cfg(cfg.n_buffer, cfg.window, device, dmel_cfg)
    n_buffer = buf.size(0)

    # 2. Model
    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train-v3] model params: {n_params/1e6:.1f}M", flush=True)

    # 3. Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    # 4. Train
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log = {"steps": [], "loss": [], "lr": [], "tok/s": []}
    initial_loss = None
    t_start = time.time()
    step_t = time.time()
    losses_recent = []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        batch = buf[idx].to(device, non_blocking=True)
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        logits = model(batch)
        loss = loss_fn(logits, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        losses_recent.append(loss.item())
        if initial_loss is None:
            initial_loss = loss.item()

        if (step + 1) % cfg.log_every == 0:
            dt = time.time() - step_t
            tok = cfg.log_every * cfg.batch_size * cfg.window * 80
            ts = tok / dt
            avg = sum(losses_recent) / len(losses_recent)
            log["steps"].append(step + 1)
            log["loss"].append(avg)
            log["lr"].append(lr)
            log["tok/s"].append(ts)
            drop = ((initial_loss - avg) / initial_loss) * 100
            print(f"[train-v3] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses_recent = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[train-v3] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[train-v3] initial loss: {initial_loss:.4f}", flush=True)
    print(f"[train-v3] final loss:   {log['loss'][-1]:.4f}  "
          f"(↓ {((initial_loss - log['loss'][-1]) / initial_loss * 100):.1f}%)",
          flush=True)
    print(f"[train-v3] uniform CE = log(80) = {math.log(80):.4f}", flush=True)

    # Save with dmel config attached so test_dmel_lm can reconstruct it.
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "dmel_cfg": asdict(dmel_cfg),
        "log": log,
        "initial_loss": initial_loss,
        "final_loss": log["loss"][-1],
        "n_params": n_params,
    }, ckpt_path)
    print(f"[train-v3] saved checkpoint to {ckpt_path}", flush=True)

    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"[train-v3] saved log to {cfg.ckpt_dir}/log.json", flush=True)


if __name__ == "__main__":
    main()
