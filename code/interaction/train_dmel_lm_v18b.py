"""v18: the unified TML stack.

Combines, in ONE model:
  - dual-stream dialogue (user + assistant audio)  [from v15/v16]
  - inner-monologue text supervision                [from v13]
  - flow-head continuous audio output               [from v17]

Per-frame input:
  frame_emb(user_audio) + role_user
  + frame_emb(asst_audio) + role_asst
  + text_emb(asst_text)
Outputs:
  flow_head → assistant audio frame t+1 (continuous mel)
  text_head → assistant text token t+1
Loss = flow_loss + text_loss_weight * text_loss

This is the full TML-Interaction architecture at small scale: text +
two audio streams in one transformer, continuous flow output, trained
on real conversational structure.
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
from flow_head import FlowHead
import text_tokenizer as ttk


@dataclass
class TrainV18bConfig:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 200
    batch_size: int = 16
    n_buffer: int = 12288
    n_steps: int = 20000
    lr: float = 3e-4
    warmup_steps: int = 1200
    weight_decay: float = 0.1
    text_loss_weight: float = 0.5
    log_every: int = 400
    ckpt_dir: str = "checkpoints/dmel_lm_v18b"


class DMelLM_v18b(nn.Module):
    """Unified: text + user audio + assistant audio → DISCRETE depth head + text head.

    v18b ablation: identical to v18 but the audio output is a discrete
    depth head (Moshi-style, like v15/v16) instead of a flow head.
    Isolates whether v18's autoregressive degradation was caused by the
    flow head's noisier feedback or by the unification itself.
    """

    def __init__(self, dim=1024, n_layers=16, n_heads=16,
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

    def losses(self, user_codes, asst_codes, asst_cont, asst_text, text_w=0.5):
        h = self.hidden(user_codes, asst_codes, asst_text)
        h_pred = h[:, :-1, :]
        # Discrete audio loss: predict assistant codes at t+1
        B, Tm1, _ = h_pred.shape
        a_logits = self.depth_head(h_pred).view(B, Tm1, self.n_channels, self.n_bins)
        flow_loss = F.cross_entropy(
            a_logits.reshape(-1, self.n_bins),
            asst_codes[:, 1:, :].reshape(-1),
        )
        # Text loss: predict assistant text token at t+1
        t_logits = self.text_head(h_pred)
        text_loss = F.cross_entropy(
            t_logits.reshape(-1, t_logits.size(-1)),
            asst_text[:, 1:].reshape(-1),
        )
        return flow_loss + text_w * text_loss, flow_loss, text_loss


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v18b] filling unified buffer of {cfg.n_buffer} windows...", flush=True)
    t0 = time.time()
    it = dialogue_text_iterator(window_frames=cfg.window, device=device,
                                 dmel_cfg=dmel_cfg)
    ua, aa, ac, at = [], [], [], []
    for u, a, c, t in it:
        ua.append(u.cpu()); aa.append(a.cpu())
        ac.append(c.cpu()); at.append(t.cpu())
        if len(ua) >= cfg.n_buffer:
            break
        if len(ua) % 2048 == 0:
            print(f"[v18b]   {len(ua)}/{cfg.n_buffer} ({time.time()-t0:.0f}s)", flush=True)
    ua = torch.stack(ua); aa = torch.stack(aa)
    ac = torch.stack(ac); at = torch.stack(at)
    print(f"[v18b] buffer: user={tuple(ua.shape)} asst={tuple(aa.shape)} "
          f"cont={tuple(ac.shape)} text={tuple(at.shape)} in {time.time()-t0:.0f}s",
          flush=True)
    return ua, aa, ac, at


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV18bConfig()
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v18b] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    ua, aa, ac, at = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = ua.size(0)

    model = DMelLM_v18b(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                       max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v18b] model params: {n_params/1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    log = {"steps": [], "flow_loss": [], "text_loss": [], "lr": []}
    t_start = time.time()
    step_t = time.time()
    fl, tl = [], []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        u = ua[idx].to(device, non_blocking=True)
        a = aa[idx].to(device, non_blocking=True)
        c = ac[idx].to(device, non_blocking=True).to(torch.bfloat16)
        t = at[idx].to(device, non_blocking=True)
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr
        loss, flow_loss, text_loss = model.losses(u, a, c, t, cfg.text_loss_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        fl.append(flow_loss.item()); tl.append(text_loss.item())
        if (step + 1) % cfg.log_every == 0:
            avg_f = sum(fl) / len(fl); avg_t = sum(tl) / len(tl)
            dt = time.time() - step_t
            ts = cfg.log_every * cfg.batch_size * cfg.window * 80 / dt
            log["steps"].append(step+1); log["flow_loss"].append(avg_f)
            log["text_loss"].append(avg_t); log["lr"].append(lr)
            print(f"[v18b] step {step+1:5d}/{cfg.n_steps}  flow={avg_f:.4f}  "
                  f"text={avg_t:.4f}  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s", flush=True)
            fl, tl = [], []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v18b] DONE in {total_t/60:.1f} min  "
          f"final flow={log['flow_loss'][-1]:.4f} text={log['text_loss'][-1]:.4f}",
          flush=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                "dmel_cfg": asdict(dmel_cfg), "log": log, "n_params": n_params},
               ckpt_path)
    print(f"[v18b] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
