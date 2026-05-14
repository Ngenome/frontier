"""v13: inner monologue at proper scale.

v6/v7 showed text head HURT audio at 1024/4096 win. v13 tests if
that flips at 16k+ aligned windows with v11's 215M arch.

Note: 16k aligned windows is ~21 min Whisper preprocessing.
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
from data_libritts_aligned import aligned_text_audio_iterator
from train_dmel_lm_v4 import DMelLM_v4
import text_tokenizer as ttk


@dataclass
class TrainV13Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 160
    batch_size: int = 32       # split the diff between v11 (16) and v12 (64)
    n_buffer: int = 16384      # 4x v7's 4096
    n_steps: int = 20000
    lr: float = 4e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    text_loss_weight: float = 1.0
    log_every: int = 500
    ckpt_dir: str = "checkpoints/dmel_lm_v13"


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v13] filling aligned buffer of {cfg.n_buffer} windows", flush=True)
    t0 = time.time()
    it = aligned_text_audio_iterator(window_frames=cfg.window, device=device,
                                       dmel_cfg=dmel_cfg, progress_every=512)
    a, t = [], []
    for ac, tc in it:
        a.append(ac.cpu()); t.append(tc.cpu())
        if len(a) >= cfg.n_buffer:
            break
    a_t = torch.stack(a, dim=0); t_t = torch.stack(t, dim=0)
    elapsed = time.time() - t0
    n_pad = int((t_t == ttk.PAD).sum())
    n_total = t_t.numel()
    print(f"[v13] buffer: audio={tuple(a_t.shape)} text={tuple(t_t.shape)} "
          f"in {elapsed:.0f}s ({(1-n_pad/n_total)*100:.1f}% non-PAD text)",
          flush=True)
    return a_t, t_t


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV13Config()
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v13] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    a_buf, t_buf = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = a_buf.size(0)

    model = DMelLM_v4(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                      max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v13] model params: {n_params/1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log = {"steps": [], "audio_loss": [], "text_loss": [], "total": [],
           "lr": [], "tok/s": []}
    initial = None
    t_start = time.time()
    step_t = time.time()
    al_recent, tl_recent = [], []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        a = a_buf[idx].to(device, non_blocking=True)
        t = t_buf[idx].to(device, non_blocking=True)
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr

        a_logits, t_logits = model(a, t)
        B, T, C, V = a_logits.shape
        a_pred = a_logits[:, :-1, :, :].reshape(-1, V)
        a_tgt = a[:, 1:, :].reshape(-1)
        a_loss = F.cross_entropy(a_pred, a_tgt)
        t_pred = t_logits[:, :-1, :].reshape(-1, t_logits.size(-1))
        t_tgt = t[:, 1:].reshape(-1)
        t_loss = F.cross_entropy(t_pred, t_tgt)
        loss = a_loss + cfg.text_loss_weight * t_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        al_recent.append(a_loss.item())
        tl_recent.append(t_loss.item())
        if initial is None: initial = a_loss.item() + t_loss.item()

        if (step + 1) % cfg.log_every == 0:
            dt = time.time() - step_t
            tok = cfg.log_every * cfg.batch_size * cfg.window * 80
            ts = tok / dt
            av_a = sum(al_recent)/len(al_recent); av_t = sum(tl_recent)/len(tl_recent)
            log["steps"].append(step+1); log["audio_loss"].append(av_a)
            log["text_loss"].append(av_t); log["total"].append(av_a+av_t)
            log["lr"].append(lr); log["tok/s"].append(ts)
            print(f"[v13] step {step+1:5d}/{cfg.n_steps}  audio={av_a:.4f}  "
                  f"text={av_t:.4f}  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s", flush=True)
            al_recent, tl_recent = [], []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v13] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v13] final audio={log['audio_loss'][-1]:.4f}  text={log['text_loss'][-1]:.4f}",
          flush=True)
    print(f"[v13] v11 ref audio={1.35} (no text), v7 ref audio={1.66} (text+1024 win)",
          flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                "dmel_cfg": asdict(dmel_cfg), "log": log, "n_params": n_params},
               ckpt_path)
    print(f"[v13] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
