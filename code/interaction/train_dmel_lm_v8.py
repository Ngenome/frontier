"""v8: v3 architecture with 4x training data (16384 windows).

Same backbone as v3 (no text head, no dialogue) but more diverse data.
Tests whether v3's plateau at loss 1.40 was data-bottlenecked.

If v8 audio loss < v3's 1.40 → v3 was data-limited
If v8 ≈ v3 → v3 was capacity-limited (need bigger model)
If v8 > v3 → unexpected; need diagnosis
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from dmel import DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from train_dmel_lm import DMelLM, loss_fn
from train_dmel_lm_v3 import TrainV3Config


@dataclass
class TrainV8Config(TrainV3Config):
    n_buffer: int = 16384
    n_steps: int = 20000
    warmup_steps: int = 1000
    log_every: int = 400
    ckpt_dir: str = "checkpoints/dmel_lm_v8"


def fill_buffer(n_buffer, window, device, dmel_cfg):
    print(f"[v8] filling buffer of {n_buffer} windows...", flush=True)
    t0 = time.time()
    it = dmel_iterator(window_frames=window, device=device,
                       dmel_cfg=dmel_cfg, data_cfg=LibriTTSConfig())
    buf = []
    for i, codes in enumerate(it):
        buf.append(codes.cpu())
        if len(buf) >= n_buffer:
            break
        if (i + 1) % 1024 == 0:
            print(f"[v8]   {i+1}/{n_buffer} ({time.time()-t0:.0f}s)", flush=True)
    buf = torch.stack(buf, dim=0)
    print(f"[v8] buffer: {tuple(buf.shape)} in {time.time()-t0:.1f}s "
          f"= ~{(buf.shape[0] * buf.shape[1] * 256 / 16000 / 60):.1f} min of audio",
          flush=True)
    return buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV8Config()
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])

    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v8] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    buf = fill_buffer(cfg.n_buffer, cfg.window, device, dmel_cfg)
    n_buffer = buf.size(0)

    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v8] model params: {n_params/1e6:.1f}M", flush=True)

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
            print(f"[v8] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses_recent = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v8] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v8] initial loss: {initial_loss:.4f}", flush=True)
    print(f"[v8] final loss:   {log['loss'][-1]:.4f}  "
          f"(↓ {((initial_loss - log['loss'][-1]) / initial_loss * 100):.1f}%)",
          flush=True)
    print(f"[v8] vs v3 (same arch, 4x less data): final 1.40", flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "dmel_cfg": asdict(dmel_cfg),
        "log": log,
        "n_params": n_params,
    }, ckpt_path)
    print(f"[v8] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
