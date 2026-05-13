"""v10: bigger model on v9 data.

v9 showed data scaling works. v10 tests if capacity is now the
bottleneck. Same data config as v9, but model jumps from 95M to ~250M
(dim=1024, 16 layers, 16 heads).

If v10 top-1 > v9's 37.81% → capacity matters now
If similar → still data-limited, more data is the answer
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import torch

from dmel import DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from train_dmel_lm import DMelLM, loss_fn


@dataclass
class TrainV10Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 160
    batch_size: int = 16
    n_buffer: int = 32768
    n_steps: int = 30000
    lr: float = 2.5e-4    # slightly lower for bigger model
    warmup_steps: int = 1500
    weight_decay: float = 0.1
    log_every: int = 500
    ckpt_dir: str = "checkpoints/dmel_lm_v10"
    libritts_split: str = "train.clean.360"


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v10] streaming from {cfg.libritts_split}, target {cfg.n_buffer} windows...",
          flush=True)
    t0 = time.time()
    it = dmel_iterator(window_frames=cfg.window, device=device,
                       dmel_cfg=dmel_cfg,
                       data_cfg=LibriTTSConfig(split=cfg.libritts_split))
    buf = []
    for i, codes in enumerate(it):
        buf.append(codes.cpu())
        if len(buf) >= cfg.n_buffer:
            break
        if (i + 1) % 2048 == 0:
            print(f"[v10]   {i+1}/{cfg.n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    buf = torch.stack(buf, dim=0)
    audio_min = buf.shape[0] * buf.shape[1] * 256 / 16000 / 60
    print(f"[v10] buffer: {tuple(buf.shape)} in {time.time()-t0:.1f}s "
          f"= ~{audio_min:.1f} min ({audio_min/60:.1f} hrs) of audio",
          flush=True)
    return buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV10Config()
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])

    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v10] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    buf = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = buf.size(0)

    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v10] model params: {n_params/1e6:.1f}M (vs v9 95M)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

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
            print(f"[v10] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses_recent = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v10] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v10] initial loss: {initial_loss:.4f}", flush=True)
    print(f"[v10] final loss:   {log['loss'][-1]:.4f}", flush=True)
    print(f"[v10] reference: v9 final 1.48", flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "dmel_cfg": asdict(dmel_cfg),
        "log": log,
        "n_params": n_params,
    }, ckpt_path)
    print(f"[v10] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
