"""Train a tiny dMel language model from scratch on LibriTTS-R.

The model: autoregressive next-dMel-frame predictor.
  - Each frame is summarized by summing 80 per-channel embeddings (one per
    mel bin code). This is a parameter-efficient way to embed a frame.
  - Backbone: small transformer (RoPE-free, learned absolute position).
  - Depth head: linear → 80 channels × 80 bins logits.
  - Loss: cross-entropy per (frame, channel), averaged.

Training strategy:
  - Pre-collect a buffer of ~256 dMel windows from LibriTTS-R streaming
    (avoids in-loop dataloader bottleneck).
  - Train on that buffer for many epochs (will overfit, that's fine — we
    want to see loss decrease).
  - Save checkpoint + loss curve.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMelConfig


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class FrameEmbedding(nn.Module):
    """Each frame has 80 channel codes ∈ [0, 80). We embed each channel with
    its own table, sum across channels → single frame embedding of dim."""

    def __init__(self, n_channels: int = 80, n_bins: int = 80, dim: int = 512):
        super().__init__()
        # One embedding table per channel: (n_channels, n_bins, dim)
        # Implemented as a single Embedding for efficiency by offsetting.
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.dim = dim
        self.emb = nn.Embedding(n_channels * n_bins, dim)
        # Register channel-offset buffer
        self.register_buffer(
            "channel_offset",
            torch.arange(n_channels) * n_bins,
            persistent=False,
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [B, T, n_channels] int64 ∈ [0, n_bins)
        offset_codes = codes + self.channel_offset  # broadcast
        emb = self.emb(offset_codes)  # [B, T, n_channels, dim]
        return emb.sum(dim=2)  # [B, T, dim]


class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.dim, self.n_heads, self.head_dim = dim, n_heads, dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, self.dim)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, n_heads, mlp_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.GELU(),
            nn.Linear(dim * mlp_mult, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DMelLM(nn.Module):
    def __init__(self, dim=512, n_layers=8, n_heads=8,
                 n_channels=80, n_bins=80, max_seq=512):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """codes: [B, T, n_channels] → logits [B, T, n_channels, n_bins]"""
        B, T, _ = codes.shape
        x = self.frame_emb(codes)
        pos_ids = torch.arange(T, device=codes.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        logits = self.depth_head(x)
        return logits.view(B, T, self.n_channels, self.n_bins)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    window: int = 256
    batch_size: int = 16
    n_buffer: int = 4096
    n_steps: int = 10000
    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    log_every: int = 200
    eval_every: int = 1000
    ckpt_dir: str = "checkpoints/dmel_lm_v2"


def fill_buffer(n_buffer: int, window: int, device: str) -> torch.Tensor:
    """Pre-collect a buffer of dMel windows from LibriTTS streaming."""
    print(f"[train] filling buffer of {n_buffer} windows...", flush=True)
    t0 = time.time()
    it = dmel_iterator(window_frames=window, device=device,
                       data_cfg=LibriTTSConfig())
    buf = []
    for i, codes in enumerate(it):
        buf.append(codes.cpu())  # offload to CPU memory; reload per batch
        if len(buf) >= n_buffer:
            break
        if (i + 1) % 32 == 0:
            print(f"[train]   {i+1}/{n_buffer} ({(time.time()-t0):.0f}s)",
                  flush=True)
    buf = torch.stack(buf, dim=0)
    print(f"[train] buffer filled: {tuple(buf.shape)} in {time.time()-t0:.1f}s",
          flush=True)
    return buf


def loss_fn(logits, target):
    """logits: [B, T, n_channels, n_bins], target: [B, T, n_channels].
    Standard causal next-frame loss: predict target[b, t, c] from input[b, :t, :].
    Since the model is causal, logits at position t are predictions for position t+1
    (we shift inside). For simplicity, predict target[t] from input[t-1], so
    logits at positions [0, T-2] predict targets at [1, T-1].
    """
    B, T, C, V = logits.shape
    pred = logits[:, :-1, :, :].reshape(-1, V)  # [B*(T-1)*C, V]
    tgt = target[:, 1:, :].reshape(-1)          # [B*(T-1)*C]
    return F.cross_entropy(pred, tgt)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainConfig()
    # Optional CLI overrides
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])
    if len(sys.argv) > 3:
        cfg.dim = int(sys.argv[3])

    print(f"[train] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    # 1. Build buffer
    buf = fill_buffer(cfg.n_buffer, cfg.window, device)  # [N, T, C] on CPU
    n_buffer = buf.size(0)

    # 2. Model
    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model params: {n_params/1e6:.1f}M", flush=True)

    # 3. Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        # cosine to 0.1×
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
        # Sample batch
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        batch = buf[idx].to(device, non_blocking=True)  # [B, T, C]

        # Set LR
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr

        # Forward
        logits = model(batch)
        loss = loss_fn(logits, batch)

        # Backward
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
            print(f"[train] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses_recent = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[train] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[train] initial loss: {initial_loss:.4f}", flush=True)
    print(f"[train] final loss:   {log['loss'][-1]:.4f}  "
          f"(↓ {((initial_loss - log['loss'][-1]) / initial_loss * 100):.1f}%)",
          flush=True)
    # Theoretical floor for uniform: log(80) = 4.382
    print(f"[train] uniform baseline (CE = log(80)): {math.log(80):.4f}",
          flush=True)

    # Save
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": cfg.__dict__,
        "log": log,
        "initial_loss": initial_loss,
        "final_loss": log["loss"][-1],
        "n_params": n_params,
    }, ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)

    # Save log separately for easy plotting
    log_path = os.path.join(cfg.ckpt_dir, "log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"[train] saved log to {log_path}", flush=True)


if __name__ == "__main__":
    main()
