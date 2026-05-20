"""v17_text: v16's 24-layer audio architecture + char-level text channel.

The "next logical step" cycle 240. v16 audio-only plateaued at Whisper
-0.935 (r17). To get comprehension, add an aligned text stream:
  user audio + assistant audio + assistant text → predict next audio + text

Text alignment is the "uniform-spread within turn" scheme already in
data_dialogue_text.py: chars are placed evenly across the frames the
assistant is speaking (Kokoro timing makes this exact), PAD elsewhere.

Architecture is v18b's UnifiedDMelTextLM but scaled to v16_r17's 24L/1024d.
Trains with discrete depth head + char-level text head + combined loss.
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
from data_dialogue_text import dialogue_text_iterator
from train_dmel_lm import FrameEmbedding, Block
import text_tokenizer as ttk


@dataclass
class TrainV17Config:
    dim: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_text: int = ttk.VOCAB_SIZE  # 40
    window: int = 200
    batch_size: int = 192
    n_buffer: int = 300000
    n_steps: int = 30000
    lr: float = 3e-4
    text_w: float = 0.5
    warmup_steps: int = 1200
    weight_decay: float = 0.1
    log_every: int = 400
    data_dirs: str = "data/synth_dialogue"
    ckpt_dir: str = "checkpoints/v17_text"


class V17TextLM(nn.Module):
    """v18b's UnifiedDMelTextLM, with the v16 24L/1024d scaling."""
    def __init__(self, dim=1024, n_layers=24, n_heads=16,
                 n_channels=80, n_bins=80, n_text=ttk.VOCAB_SIZE, max_seq=200):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        self.text_emb = nn.Embedding(n_text, dim)
        self.role_user = nn.Parameter(torch.randn(dim) * 0.02)
        self.role_asst = nn.Parameter(torch.randn(dim) * 0.02)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)
        self.text_head = nn.Linear(dim, n_text, bias=False)

    def hidden(self, user_codes, asst_codes, asst_text):
        B, T, _ = user_codes.shape
        x = (self.frame_emb(user_codes) + self.role_user
             + self.frame_emb(asst_codes) + self.role_asst
             + self.text_emb(asst_text))
        pos_ids = torch.arange(T, device=user_codes.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def losses(self, user_codes, asst_codes, asst_text, text_w=0.5):
        h = self.hidden(user_codes, asst_codes, asst_text)
        h_pred = h[:, :-1, :]
        B, Tm1, _ = h_pred.shape
        a_logits = self.depth_head(h_pred).view(B, Tm1, self.n_channels, self.n_bins)
        audio_loss = F.cross_entropy(
            a_logits.reshape(-1, self.n_bins),
            asst_codes[:, 1:, :].reshape(-1),
        )
        t_logits = self.text_head(h_pred)
        text_loss = F.cross_entropy(
            t_logits.reshape(-1, t_logits.size(-1)),
            asst_text[:, 1:].reshape(-1),
        )
        return audio_loss + text_w * text_loss, audio_loss, text_loss


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v17] filling buffer of {cfg.n_buffer} windows...", flush=True)
    t0 = time.time()
    dirs = [d.strip() for d in cfg.data_dirs.split(",") if d.strip()]
    print(f"[v17] data_dirs={dirs}", flush=True)
    it = dialogue_text_iterator(
        window_frames=cfg.window, device=device, dmel_cfg=dmel_cfg,
        data_dir=dirs if len(dirs) > 1 else dirs[0],
    )
    ua, aa, at = [], [], []   # user_codes, asst_codes, asst_text — drop cont_b
    for u, a, _c, t in it:
        ua.append(u.to(torch.uint8).cpu())
        aa.append(a.to(torch.uint8).cpu())
        at.append(t.to(torch.uint8).cpu())   # 40 vocab fits uint8
        if len(ua) >= cfg.n_buffer:
            break
        if len(ua) % 2048 == 0:
            print(f"[v17]   {len(ua)}/{cfg.n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    ua = torch.stack(ua); aa = torch.stack(aa); at = torch.stack(at)
    print(f"[v17] buffer: user={tuple(ua.shape)} asst={tuple(aa.shape)} "
          f"text={tuple(at.shape)} dtype={ua.dtype} in {time.time()-t0:.0f}s",
          flush=True)
    return ua, aa, at


def main():
    device = "cuda"
    cfg = TrainV17Config()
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
    if v := os.environ.get("FRONTIER_TEXT_W"):
        cfg.text_w = float(v)
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v17] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    ua, aa, at = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = ua.size(0)

    model = V17TextLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                      n_text=cfg.n_text, max_seq=cfg.window
                      ).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v17] model params: {n_params/1e6:.1f}M", flush=True)
    if v := os.environ.get("FRONTIER_INIT_CKPT"):
        prev = torch.load(v, map_location=device, weights_only=False)
        try:
            model.load_state_dict(prev["model"], strict=False)
            print(f"[v17] warm-started (non-strict) from {v}", flush=True)
        except Exception as e:
            print(f"[v17] init ckpt load failed: {e}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    CKPT_EVERY = 2000

    log = {"steps": [], "total_loss": [], "audio_loss": [], "text_loss": []}

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                    "dmel_cfg": asdict(dmel_cfg), "log": log,
                    "n_params": n_params}, tmp)
        os.replace(tmp, ckpt_path)

    # Per-batch codes_a dropout: with probability user_dropout, replace
    # the whole sample's user audio with zeros. Forces the model to learn
    # to USE codes_a when it's non-zero (cycle 240 diagnosis: the vanilla
    # objective lets the model do well by predicting the unconditional
    # marginal and ignoring codes_a entirely).
    user_dropout = float(os.environ.get("FRONTIER_USER_DROPOUT", "0.0"))
    if user_dropout > 0:
        print(f"[v17] codes_a dropout p={user_dropout}", flush=True)

    init_audio = None
    t0 = time.time()
    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        u = ua[idx].to(device, non_blocking=True).long()
        a = aa[idx].to(device, non_blocking=True).long()
        t = at[idx].to(device, non_blocking=True).long()
        if user_dropout > 0:
            keep = (torch.rand(u.size(0), 1, 1, device=device) >= user_dropout).long()
            u = u * keep
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr
        total, aud, txt = model.losses(u, a, t, text_w=cfg.text_w)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if init_audio is None:
            init_audio = aud.item()
        if (step + 1) % cfg.log_every == 0 or step == 0:
            tps = (step + 1) * cfg.batch_size * cfg.window * 80 / (time.time() - t0)
            print(f"[v17] step {step+1:5d}/{cfg.n_steps}  "
                  f"total={total.item():.4f}  aud={aud.item():.4f}  "
                  f"txt={txt.item():.4f}  lr={lr:.2e}  {tps/1e6:.2f}M tok/s",
                  flush=True)
            log["steps"].append(step + 1)
            log["total_loss"].append(total.item())
            log["audio_loss"].append(aud.item())
            log["text_loss"].append(txt.item())
        if (step + 1) % CKPT_EVERY == 0:
            _save_ckpt()
            print(f"[v17] checkpoint saved at step {step+1}", flush=True)

    _save_ckpt()
    elapsed = time.time() - t0
    print(f"\n[v17] DONE in {elapsed/60:.1f} min", flush=True)
    print(f"[v17] final total={total.item():.4f} aud={aud.item():.4f} "
          f"txt={txt.item():.4f}", flush=True)
    print(f"[v17] saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
