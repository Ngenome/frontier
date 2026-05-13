"""v4: dMel-LM with inner monologue (text + audio jointly).

Architecture:
  - Per-frame input embedding = audio_frame_emb(audio_codes) + text_emb(text_tok)
  - Backbone: same small transformer as v3
  - Two heads:
      depth_head — predicts 80 mel-bin codes from frame's hidden state
      text_head  — predicts next text token (PAD or char) from same hidden state
  - Loss = audio_CE + α × text_CE  (α=1 by default; tune later)

Training data: LibriTTS-R clean-100 streamed via data_libritts_text.py.
Each window yields (audio_codes [W, 80], text_codes [W]) aligned by uniform
spread of text characters across audio frames.

Per Moshi paper: inner monologue cuts NLL 4.36 → 2.77 and increases spoken
QA WebQ accuracy from 9% to 26.6%. We don't expect that scale of jump with
our tiny model + brief training, but the loss curve should clearly drop
faster than v3 and the model should learn something about phonemes.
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
from data_libritts_text import text_audio_iterator
from data_libritts import LibriTTSConfig
from train_dmel_lm import FrameEmbedding, Block  # reuse
import text_tokenizer as ttk


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class DMelLM_v4(nn.Module):
    """v3 + text embedding + text head."""

    def __init__(self, dim=768, n_layers=12, n_heads=12,
                 n_channels=80, n_bins=80, n_text_vocab=ttk.VOCAB_SIZE,
                 max_seq=160):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.n_text_vocab = n_text_vocab
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        self.text_emb = nn.Embedding(n_text_vocab, dim)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)
        self.text_head = nn.Linear(dim, n_text_vocab, bias=False)

    def forward(self, audio_codes, text_codes):
        """audio_codes: [B, T, n_channels]  text_codes: [B, T]
        Returns: (audio_logits [B, T, channels, bins], text_logits [B, T, vocab]).
        """
        B, T, _ = audio_codes.shape
        x = self.frame_emb(audio_codes) + self.text_emb(text_codes)
        pos_ids = torch.arange(T, device=audio_codes.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm(x)
        a_logits = self.depth_head(h).view(B, T, self.n_channels, self.n_bins)
        t_logits = self.text_head(h)
        return a_logits, t_logits


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
@dataclass
class TrainV4Config:
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    window: int = 160
    batch_size: int = 16
    n_buffer: int = 4096
    n_steps: int = 10000
    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    text_loss_weight: float = 1.0
    log_every: int = 200
    ckpt_dir: str = "checkpoints/dmel_lm_v4"


def fill_buffer_v4(n_buffer, window, device, dmel_cfg):
    print(f"[v4] filling paired buffer of {n_buffer} windows...", flush=True)
    t0 = time.time()
    it = text_audio_iterator(window_frames=window, device=device,
                              dmel_cfg=dmel_cfg, data_cfg=LibriTTSConfig())
    audio_buf, text_buf = [], []
    for i, (a, t) in enumerate(it):
        audio_buf.append(a.cpu())
        text_buf.append(t.cpu())
        if len(audio_buf) >= n_buffer:
            break
        if (i + 1) % 256 == 0:
            print(f"[v4]   {i+1}/{n_buffer} ({time.time()-t0:.0f}s)", flush=True)
    a_t = torch.stack(audio_buf, dim=0)
    t_t = torch.stack(text_buf, dim=0)
    print(f"[v4] paired buffer: audio={tuple(a_t.shape)} text={tuple(t_t.shape)} "
          f"in {time.time()-t0:.1f}s", flush=True)
    # Text statistics
    n_pad = int((t_t == ttk.PAD).sum())
    n_total = t_t.numel()
    print(f"[v4]   text: {(1 - n_pad/n_total)*100:.1f}% non-PAD frames "
          f"(speech rate {(1 - n_pad/n_total) * 100:.0f} chars per 100 frames)",
          flush=True)
    return a_t, t_t


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV4Config()
    if len(sys.argv) > 2:
        cfg.n_steps = int(sys.argv[2])

    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v4] device={device} cfg={cfg}", flush=True)
    print(f"[v4] dmel_cfg={dmel_cfg}", flush=True)
    torch.manual_seed(0)

    audio_buf, text_buf = fill_buffer_v4(cfg.n_buffer, cfg.window, device, dmel_cfg)
    n_buffer = audio_buf.size(0)

    model = DMelLM_v4(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                      max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v4] model params: {n_params/1e6:.1f}M  "
          f"(text head adds ~{cfg.dim * ttk.VOCAB_SIZE / 1e3:.1f}K)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log = {"steps": [], "audio_loss": [], "text_loss": [], "total_loss": [],
           "lr": [], "tok/s": []}
    initial_total = None
    t_start = time.time()
    step_t = time.time()
    a_losses_recent, t_losses_recent = [], []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        a_batch = audio_buf[idx].to(device, non_blocking=True)
        t_batch = text_buf[idx].to(device, non_blocking=True)

        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr

        a_logits, t_logits = model(a_batch, t_batch)
        # Audio loss — same as v3
        B, T, C, V = a_logits.shape
        a_pred = a_logits[:, :-1, :, :].reshape(-1, V)
        a_tgt = a_batch[:, 1:, :].reshape(-1)
        a_loss = F.cross_entropy(a_pred, a_tgt)
        # Text loss — predict next text token
        t_pred = t_logits[:, :-1, :].reshape(-1, t_logits.size(-1))
        t_tgt = t_batch[:, 1:].reshape(-1)
        t_loss = F.cross_entropy(t_pred, t_tgt)

        loss = a_loss + cfg.text_loss_weight * t_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        a_losses_recent.append(a_loss.item())
        t_losses_recent.append(t_loss.item())
        if initial_total is None:
            initial_total = a_loss.item() + t_loss.item()

        if (step + 1) % cfg.log_every == 0:
            dt = time.time() - step_t
            tok = cfg.log_every * cfg.batch_size * cfg.window * 80
            ts = tok / dt
            a_avg = sum(a_losses_recent) / len(a_losses_recent)
            t_avg = sum(t_losses_recent) / len(t_losses_recent)
            total = a_avg + t_avg
            log["steps"].append(step + 1)
            log["audio_loss"].append(a_avg)
            log["text_loss"].append(t_avg)
            log["total_loss"].append(total)
            log["lr"].append(lr)
            log["tok/s"].append(ts)
            print(f"[v4] step {step+1:5d}/{cfg.n_steps}  "
                  f"audio={a_avg:.4f}  text={t_avg:.4f}  total={total:.4f}  "
                  f"lr={lr:.2e}  {ts/1e6:5.2f}M tok/s",
                  flush=True)
            a_losses_recent, t_losses_recent = [], []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v4] DONE in {total_t/60:.1f} min", flush=True)
    print(f"[v4] initial total: {initial_total:.4f}", flush=True)
    print(f"[v4] final audio={log['audio_loss'][-1]:.4f}  "
          f"text={log['text_loss'][-1]:.4f}  "
          f"total={log['total_loss'][-1]:.4f}", flush=True)
    print(f"[v4] uniform baselines: audio log(80)={math.log(80):.4f}  "
          f"text log({ttk.VOCAB_SIZE})={math.log(ttk.VOCAB_SIZE):.4f}",
          flush=True)

    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "dmel_cfg": asdict(dmel_cfg),
        "log": log,
        "n_params": n_params,
    }, ckpt_path)
    print(f"[v4] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
