"""v15: dual-stream dialogue model.

The model is the ASSISTANT. It sees:
  - user stream (track A) up to time t
  - its own stream (track B) up to time t
and predicts its own next frame (track B at t+1).

Per-frame input = frame_emb(a[t]) + role_user
                 + frame_emb(b[t]) + role_asst
Both streams share the audio FrameEmbedding (audio codes are codes),
distinguished by learned per-role vectors.

Loss: CE on assistant-stream next-frame prediction only.

Unlike v5 (fake paired clips, turn marker ignored), v15 trains on REAL
conversational structure — the assistant turns actually respond to the
user turns, timing is natural.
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
from data_dialogue import dialogue_iterator
from train_dmel_lm import FrameEmbedding, Block, loss_fn


@dataclass
class TrainV16Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 200
    batch_size: int = 16
    n_buffer: int = 120000   # was 16384 — bumped to use much more of the
                             # 14.5k-dialogue corpus (~261k windows available);
                             # ~30GB CPU RAM, fits comfortably in 61GB
    n_steps: int = 20000
    lr: float = 3e-4
    warmup_steps: int = 1200
    weight_decay: float = 0.1
    log_every: int = 400
    ckpt_dir: str = "checkpoints/dmel_lm_v16_xl"  # _xl = retrained on the
                                                  # full 14.5k-dialogue corpus
                                                  # (original v16 preserved)
    # Comma-separated list of dirs to pool .npz from. Override via
    # FRONTIER_DATA_DIRS so v16_xxl can train on DailyDialog + LLM corpus
    # without forking the file.
    data_dirs: str = "data/synth_dialogue"


class DMelLM_v15(nn.Module):
    """Dual-stream: user + assistant audio, predicts assistant next frame."""

    def __init__(self, dim=768, n_layers=12, n_heads=12,
                 n_channels=80, n_bins=80, max_seq=200):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        # Learned per-role vectors so the model can tell the streams apart
        self.role_user = nn.Parameter(torch.randn(dim) * 0.02)
        self.role_asst = nn.Parameter(torch.randn(dim) * 0.02)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)

    def forward(self, codes_a, codes_b):
        """codes_a, codes_b: [B, T, n_channels] int64.
        Returns assistant-stream logits [B, T, n_channels, n_bins]."""
        B, T, _ = codes_a.shape
        a_emb = self.frame_emb(codes_a) + self.role_user
        b_emb = self.frame_emb(codes_b) + self.role_asst
        x = a_emb + b_emb
        pos_ids = torch.arange(T, device=codes_a.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm(x)
        return self.depth_head(h).view(B, T, self.n_channels, self.n_bins)


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v16] filling dialogue buffer of {cfg.n_buffer} windows...", flush=True)
    t0 = time.time()
    dirs = [d.strip() for d in cfg.data_dirs.split(",") if d.strip()]
    print(f"[v16] data_dirs={dirs}", flush=True)
    it = dialogue_iterator(window_frames=cfg.window, device=device,
                           dmel_cfg=dmel_cfg,
                           data_dir=dirs if len(dirs) > 1 else dirs[0])
    a_buf, b_buf = [], []
    # Codes are dMel indices in [0, n_bins) with n_bins=80, so uint8 fits
    # comfortably. Storing as int64 OOM-killed the 170k-window combo run
    # (cycle 237: 63GB anon-rss vs 61GB cap); uint8 cuts buffer RAM 8x.
    # Cast back to long at training time before embedding lookup.
    for ca, cb in it:
        a_buf.append(ca.to(torch.uint8).cpu())
        b_buf.append(cb.to(torch.uint8).cpu())
        if len(a_buf) >= cfg.n_buffer:
            break
        if (len(a_buf)) % 512 == 0:
            print(f"[v16]   {len(a_buf)}/{cfg.n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    a_buf = torch.stack(a_buf, dim=0)
    b_buf = torch.stack(b_buf, dim=0)
    print(f"[v16] buffer: a={tuple(a_buf.shape)} b={tuple(b_buf.shape)} "
          f"dtype={a_buf.dtype} in {time.time()-t0:.0f}s", flush=True)
    return a_buf, b_buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV16Config()
    # Env-var overrides so v16_xxl (combo corpus) can launch without forking
    # this file. Pass FRONTIER_DATA_DIRS as a comma-separated list and
    # FRONTIER_CKPT_DIR to override the checkpoint output dir.
    if v := os.environ.get("FRONTIER_DATA_DIRS"):
        cfg.data_dirs = v
    if v := os.environ.get("FRONTIER_CKPT_DIR"):
        cfg.ckpt_dir = v
    if v := os.environ.get("FRONTIER_N_BUFFER"):
        cfg.n_buffer = int(v)
    if v := os.environ.get("FRONTIER_N_STEPS"):
        cfg.n_steps = int(v)
    if v := os.environ.get("FRONTIER_LR"):
        cfg.lr = float(v)
    if v := os.environ.get("FRONTIER_BATCH_SIZE"):
        cfg.batch_size = int(v)
    if v := os.environ.get("FRONTIER_N_LAYERS"):
        cfg.n_layers = int(v)
    if v := os.environ.get("FRONTIER_DIM"):
        cfg.dim = int(v)
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v16] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    a_buf, b_buf = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = a_buf.size(0)

    model = DMelLM_v15(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                       max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v16] model params: {n_params/1e6:.1f}M", flush=True)
    # Warm-start: load weights from a prior ckpt before training.
    # Use FRONTIER_INIT_CKPT=path/to/ckpt.pt to continue from there.
    # Optimizer state is NOT loaded (we re-warmup the LR), so this is a
    # weight-init transfer, not a true resume.
    if v := os.environ.get("FRONTIER_INIT_CKPT"):
        prev = torch.load(v, map_location=device, weights_only=False)
        model.load_state_dict(prev["model"])
        prev_log = prev.get("log") or {}
        prev_steps = (prev_log.get("steps") or ["?"])[-1] if isinstance(prev_log, dict) else "?"
        print(f"[v16] warm-started from {v} (prev ended at step {prev_steps})",
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    CKPT_EVERY = 2000  # periodic atomic checkpoint — a crash loses at most
                       # ~this many steps, not the whole run (cycle-226 lesson)

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                    "dmel_cfg": asdict(dmel_cfg), "log": log,
                    "n_params": n_params}, tmp)
        os.replace(tmp, ckpt_path)

    log = {"steps": [], "loss": [], "lr": [], "tok/s": []}
    initial = None
    t_start = time.time()
    step_t = time.time()
    losses = []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        a = a_buf[idx].to(device, non_blocking=True).long()
        b = b_buf[idx].to(device, non_blocking=True).long()
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr
        logits = model(a, b)
        # Loss: predict assistant stream b's next frame
        loss = loss_fn(logits, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if initial is None: initial = loss.item()
        if (step + 1) % cfg.log_every == 0:
            dt = time.time() - step_t
            tok = cfg.log_every * cfg.batch_size * cfg.window * 80
            ts = tok / dt
            avg = sum(losses) / len(losses)
            log["steps"].append(step+1); log["loss"].append(avg)
            log["lr"].append(lr); log["tok/s"].append(ts)
            drop = ((initial - avg) / initial) * 100
            print(f"[v16] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s", flush=True)
            losses = []
            step_t = time.time()
        if (step + 1) % CKPT_EVERY == 0:
            _save_ckpt()
            print(f"[v16] checkpoint saved at step {step+1}", flush=True)

    total_t = time.time() - t_start
    print(f"\n[v16] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v16] final loss: {log['loss'][-1]:.4f}", flush=True)

    _save_ckpt()
    print(f"[v16] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
