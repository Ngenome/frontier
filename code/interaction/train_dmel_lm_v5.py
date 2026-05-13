"""v5: dMel-LM trained on speaker-paired LibriTTS windows.

Same DMelLM architecture as v3 — single transformer with depth head, no
text supervision. The novelty is in the DATA: each training window is
two different-speaker LibriTTS clips concatenated with a turn-boundary
frame. This exercises the dual-stream concept at the data level (model
must learn that turn boundaries change speaker characteristics) without
needing a multi-stream architecture.

If v5 works: the model should produce different-speaker output after a
turn-boundary frame, NOT a continuation of the prior speaker.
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

from dmel import DMelConfig
from data_libritts_pairs import pair_iterator
from train_dmel_lm import DMelLM, loss_fn


@dataclass
class TrainV5Config:
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    half_window: int = 80         # per-speaker window; total = 161 (with boundary)
    batch_size: int = 16
    n_buffer: int = 4096
    n_steps: int = 10000
    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    log_every: int = 200
    ckpt_dir: str = "checkpoints/dmel_lm_v5"

    @property
    def window(self) -> int:
        return 2 * self.half_window + 1  # total sequence length


def fill_buffer_v5(n_buffer, half_window, device, dmel_cfg):
    print(f"[v5] filling paired buffer of {n_buffer} pairs "
          f"(each {2*half_window+1} frames)...", flush=True)
    t0 = time.time()
    it = pair_iterator(window_frames=half_window, device=device, dmel_cfg=dmel_cfg)
    buf = []
    for i, codes in enumerate(it):
        buf.append(codes.cpu())
        if len(buf) >= n_buffer:
            break
        if (i + 1) % 256 == 0:
            print(f"[v5]   {i+1}/{n_buffer} ({time.time()-t0:.0f}s)", flush=True)
    buf = torch.stack(buf, dim=0)
    print(f"[v5] paired buffer: {tuple(buf.shape)} in {time.time()-t0:.1f}s",
          flush=True)
    return buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV5Config()
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])

    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v5] device={device} cfg={cfg}", flush=True)
    print(f"[v5] sequence length per example: {cfg.window} frames "
          f"(2 × {cfg.half_window} + 1 boundary)", flush=True)
    torch.manual_seed(0)

    buf = fill_buffer_v5(cfg.n_buffer, cfg.half_window, device, dmel_cfg)
    n_buffer = buf.size(0)

    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v5] model params: {n_params/1e6:.1f}M", flush=True)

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
            print(f"[v5] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses_recent = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v5] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v5] initial loss: {initial_loss:.4f}", flush=True)
    print(f"[v5] final loss:   {log['loss'][-1]:.4f}  "
          f"(↓ {((initial_loss - log['loss'][-1]) / initial_loss * 100):.1f}%)",
          flush=True)
    print(f"[v5] uniform CE = log(80) = {math.log(80):.4f}", flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "dmel_cfg": asdict(dmel_cfg),
        "log": log,
        "n_params": n_params,
    }, ckpt_path)
    print(f"[v5] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
