"""v17: audio model with FLOW-HEAD output (TML-faithful).

Identical to v11's audio backbone (215M, dim=1024, 16 layers) EXCEPT
the output head: instead of a discrete depth head predicting 80 ordinal
bins per channel, v17 uses a conditional flow-matching head that
produces CONTINUOUS mel vectors (Lipman 2022, TML's actual design).

One-variable change vs v11: output head discrete → continuous flow.
Lets us directly test whether the flow head helps (it avoids the
80-bin quantization ceiling).

Input is still dMel discrete codes (matches TML — dMel input embedding).
Target is the continuous normalized log-mel (dmel.encode_continuous).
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

from dmel import DMel, DMelConfig
from data_libritts import LibriTTSConfig
from train_dmel_lm import FrameEmbedding, Block
from flow_head import FlowHead


@dataclass
class TrainV17Config:
    dim: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    window: int = 160
    batch_size: int = 16
    n_buffer: int = 16384
    n_steps: int = 20000
    lr: float = 3e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    log_every: int = 400
    ckpt_dir: str = "checkpoints/dmel_lm_v17"
    libritts_split: str = "train.clean.360"


class DMelLM_v17(nn.Module):
    """dMel discrete input embedding + transformer + FLOW HEAD output."""

    def __init__(self, dim=1024, n_layers=16, n_heads=16,
                 n_channels=80, n_bins=80, max_seq=160):
        super().__init__()
        self.dim = dim
        self.n_channels = n_channels
        self.frame_emb = FrameEmbedding(n_channels, n_bins, dim)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.flow_head = FlowHead(dim=dim, n_mels=n_channels, hidden=512)

    def hidden(self, codes):
        """codes [B,T,C] → backbone hidden states [B,T,dim]."""
        B, T, _ = codes.shape
        x = self.frame_emb(codes)
        pos_ids = torch.arange(T, device=codes.device)
        x = x + self.pos(pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def flow_loss(self, codes, cont_mel):
        """codes [B,T,C] (input), cont_mel [B,T,C] (continuous target).
        Predicts frame t+1's continuous mel from hidden at t."""
        h = self.hidden(codes)
        # h[t] predicts cont_mel[t+1]
        h_pred = h[:, :-1, :]
        target = cont_mel[:, 1:, :]
        return self.flow_head.flow_loss(target, h_pred)


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v17] streaming {cfg.libritts_split}, {cfg.n_buffer} windows", flush=True)
    from datasets import load_dataset
    import torchaudio
    dmel = DMel(dmel_cfg, device=device)
    ds = load_dataset(LibriTTSConfig(split=cfg.libritts_split).repo_id,
                      LibriTTSConfig().config_name, split=cfg.libritts_split,
                      streaming=True)
    resampler_cache = {}
    code_buf, cont_buf = [], []
    t0 = time.time()
    for ex in ds:
        audio = ex["audio"]
        wav = torch.from_numpy(audio["array"]).float().to(device)
        sr = audio["sampling_rate"]
        if sr != dmel_cfg.sample_rate:
            if sr not in resampler_cache:
                resampler_cache[sr] = torchaudio.transforms.Resample(
                    sr, dmel_cfg.sample_rate).to(device)
            wav = resampler_cache[sr](wav)
        codes, cont = dmel.encode_continuous(wav)
        codes, cont = codes[0], cont[0]
        n = codes.size(0)
        if n < cfg.window:
            continue
        for start in range(0, n - cfg.window + 1, cfg.window):
            code_buf.append(codes[start:start + cfg.window].cpu())
            cont_buf.append(cont[start:start + cfg.window].cpu())
            if len(code_buf) >= cfg.n_buffer:
                break
        if len(code_buf) >= cfg.n_buffer:
            break
        if len(code_buf) % 4096 < cfg.window // 10 + 1:
            print(f"[v17]   {len(code_buf)}/{cfg.n_buffer} ({time.time()-t0:.0f}s)",
                  flush=True)
    code_buf = torch.stack(code_buf, dim=0)
    cont_buf = torch.stack(cont_buf, dim=0)
    print(f"[v17] buffer: codes={tuple(code_buf.shape)} cont={tuple(cont_buf.shape)} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return code_buf, cont_buf


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    cfg = TrainV17Config()
    dmel_cfg = DMelConfig.hifigan_compatible()
    print(f"[v17] device={device} cfg={cfg}", flush=True)
    torch.manual_seed(0)

    code_buf, cont_buf = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = code_buf.size(0)

    model = DMelLM_v17(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                       max_seq=cfg.window).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v17] model params: {n_params/1e6:.1f}M "
          f"(flow head: {sum(p.numel() for p in model.flow_head.parameters())/1e6:.2f}M)",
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
        codes = code_buf[idx].to(device, non_blocking=True)
        cont = cont_buf[idx].to(device, non_blocking=True).to(torch.bfloat16)
        lr = lr_at(step)
        for g in opt.param_groups: g["lr"] = lr
        loss = model.flow_loss(codes, cont)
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
            print(f"[v17] step {step+1:5d}/{cfg.n_steps}  flow_loss={avg:.4f}  "
                  f"(↓{drop:5.1f}%)  lr={lr:.2e}  {ts/1e6:5.2f}M tok/s", flush=True)
            losses = []
            step_t = time.time()

    total_t = time.time() - t_start
    print(f"\n[v17] DONE in {total_t/60:.1f} min  final flow_loss={log['loss'][-1]:.4f}",
          flush=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, "ckpt.pt")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                "dmel_cfg": asdict(dmel_cfg), "log": log, "n_params": n_params},
               ckpt_path)
    print(f"[v17] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
