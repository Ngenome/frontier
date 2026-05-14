"""v19: the unified TML stack (v18b architecture) retrained on the
enlarged, disfluency-enriched dialogue corpus.

v18b root cause (cycle 180): the text head memorized (text_loss -> 0.001)
because 12288 buffer windows was too few relative to text-head capacity.
A memorized text head emits degenerate tokens that, fed back through
text_emb during autoregressive generation, poison the audio prediction.

v19 is the data-scale test of that hypothesis: IDENTICAL model and step
budget to v18b, but the buffer now holds the ENTIRE 9075-dialogue clean
corpus (~88k windows, vs v18b's 12288) — every unique window, no
repeated-subset. If the wall was data starvation, the text head should
now generalize instead of memorize, and autoregressive generation
should hold up.

Batch size stays at 16: v12 already showed bigger batches widen the
generalization gap at this scale, which is the opposite of what we want
against memorization.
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
from train_dmel_lm_v18b import DMelLM_v18b, fill_buffer


@dataclass
class TrainV19Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 200
    batch_size: int = 16
    n_buffer: int = 90000          # > total available — loads the ENTIRE corpus
    n_steps: int = 20000           # same step budget; more buffer => fewer repeats
    lr: float = 3e-4
    warmup_steps: int = 1200
    weight_decay: float = 0.1
    text_loss_weight: float = 0.5
    log_every: int = 400
    ckpt_dir: str = "checkpoints/dmel_lm_v19"


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV19Config()
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v19] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    ua, aa, ac, at = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = ua.size(0)

    model = DMelLM_v18b(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                        max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v19] model params: {n_params/1e6:.1f}M  buffer: {n_buffer} windows",
          flush=True)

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
            print(f"[v19] step {step+1:5d}/{cfg.n_steps}  audio={avg_f:.4f}  "
                  f"text={avg_t:.4f}  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s", flush=True)
            fl, tl = [], []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v19] DONE in {total_t/60:.1f} min  "
          f"final audio={log['flow_loss'][-1]:.4f} text={log['text_loss'][-1]:.4f}",
          flush=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                "dmel_cfg": asdict(dmel_cfg), "log": log, "n_params": n_params},
               ckpt_path)
    print(f"[v19] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
