"""v14: audio + video multimodal (hMLP-based visual stream).

Per-frame fusion:
  audio_emb[t] = FrameEmbedding(audio_codes[t])
  video_emb[t] = hMLP(video_frame[map(t)]).mean(over patches)
  input[t]     = audio_emb[t] + video_emb[t]
where map(t) = round(t * video_fps / audio_fps).

Trains on LRS3 test split (~1 hr). Will not beat v11 on audio quality
(too little data) but validates the multimodal architecture works
end-to-end.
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
from data_lrs3 import lrs3_iterator
from train_dmel_lm import FrameEmbedding, Block, loss_fn
from hmlp import HMLP


@dataclass
class TrainV14Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    audio_frames: int = 160        # 2.56s at hop=256
    video_frames: int = 64         # 2.56s at 25fps
    batch_size: int = 8
    n_buffer: int = 1024           # LRS3 test has ~1300 clips
    n_steps: int = 5000
    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    patch_size: int = 48           # 4 patches per 96x96 frame
    log_every: int = 200
    ckpt_dir: str = "checkpoints/dmel_lm_v14"


class DMelLM_v14(nn.Module):
    """Audio + Video fused via additive per-frame embedding."""

    def __init__(self, dim=1024, n_layers=16, n_heads=16,
                 n_channels=80, n_bins=80, max_seq=160,
                 patch_size=48, frame_h=96, frame_w=96):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        self.hmlp = HMLP(frame_h=frame_h, frame_w=frame_w,
                         patch_size=patch_size, dim=dim, in_channels=1,
                         hidden_mult=2)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)

    def forward(self, audio_codes, video_frames):
        """
        audio_codes:  [B, T_a, n_channels] int64
        video_frames: [B, T_v, H, W] uint8 or float
        T_a should be a multiple of T_v's frame rate (e.g., T_a=160 T_v=64
        meaning each video frame corresponds to T_a / T_v = 2.5 audio frames).
        """
        B, T_a, _ = audio_codes.shape
        B2, T_v, H, W = video_frames.shape
        assert B == B2
        # 1. Audio embedding
        a_emb = self.frame_emb(audio_codes)  # [B, T_a, dim]
        # 2. Video embedding
        v_patches = self.hmlp(video_frames)  # [B, T_v, n_patches, dim]
        v_emb_per_frame = v_patches.mean(dim=2)  # [B, T_v, dim]
        # 3. Temporal alignment: each audio frame t_a maps to video frame
        #    floor(t_a * T_v / T_a)
        ratio = T_v / T_a
        v_idx = (torch.arange(T_a, device=audio_codes.device).float() * ratio).long()
        v_idx = v_idx.clamp(max=T_v - 1)
        v_emb_aligned = v_emb_per_frame[:, v_idx, :]  # [B, T_a, dim]
        # 4. Add
        x = a_emb + v_emb_aligned
        # 5. Position + transformer
        pos_ids = torch.arange(T_a, device=audio_codes.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm(x)
        logits = self.depth_head(h).view(B, T_a, self.n_channels, self.n_bins)
        return logits


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v14] filling LRS3 buffer of {cfg.n_buffer} clips...", flush=True)
    t0 = time.time()
    it = lrs3_iterator(n_audio_frames=cfg.audio_frames, device=device,
                       dmel_cfg=dmel_cfg)
    a_buf, v_buf = [], []
    for ac, vf in it:
        a_buf.append(ac.cpu())
        v_buf.append(vf.cpu())
        if len(a_buf) >= cfg.n_buffer:
            break
        if (len(a_buf) + 1) % 128 == 0:
            print(f"[v14]   {len(a_buf)}/{cfg.n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    a_buf = torch.stack(a_buf, dim=0)
    v_buf = torch.stack(v_buf, dim=0)
    print(f"[v14] buffer: audio={tuple(a_buf.shape)} video={tuple(v_buf.shape)} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return a_buf, v_buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV14Config()
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v14] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    a_buf, v_buf = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = a_buf.size(0)

    model = DMelLM_v14(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                       max_seq=cfg.audio_frames,
                       patch_size=cfg.patch_size).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v14] model params: {n_params/1e6:.1f}M  "
          f"(includes hMLP: {sum(p.numel() for p in model.hmlp.parameters())/1e6:.1f}M)",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log = {"steps": [], "loss": [], "lr": [], "tok/s": []}
    initial = None
    t_start = time.time()
    step_t = time.time()
    losses = []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        a = a_buf[idx].to(device, non_blocking=True)
        v = v_buf[idx].to(device, non_blocking=True)
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr
        logits = model(a, v)
        loss = loss_fn(logits, a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if initial is None: initial = loss.item()
        if (step + 1) % cfg.log_every == 0:
            dt = time.time() - step_t
            tok = cfg.log_every * cfg.batch_size * cfg.audio_frames * 80
            ts = tok / dt
            avg = sum(losses) / len(losses)
            log["steps"].append(step+1); log["loss"].append(avg)
            log["lr"].append(lr); log["tok/s"].append(ts)
            drop = ((initial - avg) / initial) * 100
            print(f"[v14] step {step+1:5d}/{cfg.n_steps}  loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            losses = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v14] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v14] final loss: {log['loss'][-1]:.4f} (v11 audio-only ref 1.35)",
          flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                "dmel_cfg": asdict(dmel_cfg), "log": log, "n_params": n_params},
               ckpt_path)
    print(f"[v14] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
