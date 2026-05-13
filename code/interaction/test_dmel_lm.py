"""Test harness for the trained dMel-LM.

Three modes:
  1. eval — measure per-channel top-k accuracy on held-out LibriTTS windows.
  2. generate — feed a seed clip, sample N continuation frames, decode to WAV.
  3. roundtrip — encode a real clip with dMel and decode back, verify Griffin-
     Lim quality on real speech (not synthetic). This is the sanity check
     we couldn't do at cycle 125 with sine inputs.

Designed so the user can run any of these post-training to see what the
model and the audio pipeline actually do.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

from dmel import DMel, DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from train_dmel_lm import DMelLM, TrainConfig


def load_model(ckpt_path: str, device: str = "cuda"):
    """Load a trained DMelLM from a checkpoint. Returns (model, cfg, log)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ckpt["cfg"])
    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt.get("log", {})


@torch.no_grad()
def eval_topk(model, cfg, device: str = "cuda", n_windows: int = 32, ks=(1, 5, 10)):
    """Measure top-k accuracy on n_windows held-out LibriTTS windows.
    For each position t > 0, predict the codes at t from the model's logits
    at position t-1. Reports per-k accuracy aggregated over (window, frame,
    channel) tuples.
    """
    print(f"[eval] collecting {n_windows} held-out windows...", flush=True)
    # Use the train.clean.360 subset so we don't repeat training data.
    data_cfg = LibriTTSConfig(split="train.clean.360")
    it = dmel_iterator(window_frames=cfg.window, device=device, data_cfg=data_cfg)
    correct = {k: 0 for k in ks}
    total = 0
    for i, codes in enumerate(it):
        if i >= n_windows:
            break
        batch = codes.unsqueeze(0)  # [1, T, C]
        logits = model(batch)  # [1, T, C, V]
        # Predict target[t] from logits at t-1
        pred = logits[0, :-1, :, :]  # [T-1, C, V]
        tgt = codes[1:]              # [T-1, C]
        # Top-k
        for k in ks:
            topk = pred.topk(k, dim=-1).indices  # [T-1, C, k]
            match = (topk == tgt.unsqueeze(-1)).any(dim=-1)  # [T-1, C]
            correct[k] += int(match.sum().item())
        total += tgt.numel()
    out = {f"top{k}_acc": correct[k] / total for k in ks}
    out["uniform_baseline_top1"] = 1.0 / 80
    out["n_predictions"] = total
    return out


@torch.no_grad()
def generate_continuation(model, cfg, seed_codes: torch.Tensor,
                          n_new_frames: int = 50,
                          temperature: float = 1.0,
                          greedy: bool = True,
                          device: str = "cuda") -> torch.Tensor:
    """Given seed_codes [T_seed, n_channels], sample n_new_frames continuation.
    Returns [T_seed + n_new_frames, n_channels]."""
    out = seed_codes.clone()
    for _ in range(n_new_frames):
        # Truncate to model's max sequence
        ctx = out[-cfg.window + 1:].unsqueeze(0)  # [1, T, C]
        logits = model(ctx)
        last = logits[0, -1, :, :]  # [C, V] — next-frame prediction
        if greedy:
            next_codes = last.argmax(dim=-1)
        else:
            probs = F.softmax(last.float() / temperature, dim=-1)
            next_codes = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out = torch.cat([out, next_codes.unsqueeze(0)], dim=0)
    return out


def cmd_eval(args):
    device = "cuda"
    model, cfg, log = load_model(args.ckpt, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[eval] loaded model: {n_params/1e6:.1f}M params", flush=True)
    if log:
        steps = log.get("steps", [])
        losses = log.get("loss", [])
        if steps:
            print(f"[eval] training: {steps[-1]} steps  initial loss={losses[0]:.3f}  "
                  f"final loss={losses[-1]:.3f}", flush=True)
    metrics = eval_topk(model, cfg, device=device, n_windows=args.n_windows)
    print(f"[eval] {metrics}", flush=True)
    print(f"[eval] uniform top-1 baseline: {1/80:.4f}", flush=True)
    print(f"[eval] model top-1 / uniform: {metrics['top1_acc'] / (1/80):.1f}x", flush=True)


def cmd_generate(args):
    device = "cuda"
    model, cfg, _ = load_model(args.ckpt, device)
    dmel = DMel(DMelConfig(), device=device)
    # Pull a seed clip from LibriTTS test
    print(f"[gen] fetching seed clip from LibriTTS test set...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = dmel_iterator(window_frames=cfg.window, device=device, data_cfg=data_cfg)
    seed_codes = next(it)  # [T, C]
    n_seed = args.n_seed_frames if args.n_seed_frames > 0 else cfg.window // 4
    seed = seed_codes[:n_seed]
    print(f"[gen] seed: {n_seed} frames  ({n_seed * 0.01:.2f}s of audio)",
          flush=True)
    # Generate
    print(f"[gen] generating {args.n_new_frames} continuation frames "
          f"({args.n_new_frames * 0.01:.2f}s)  greedy={args.greedy}  "
          f"temp={args.temperature}...", flush=True)
    full = generate_continuation(model, cfg, seed,
                                  n_new_frames=args.n_new_frames,
                                  temperature=args.temperature,
                                  greedy=args.greedy,
                                  device=device)
    print(f"[gen] output codes shape: {tuple(full.shape)}", flush=True)
    print(f"[gen] codes range: [{int(full.min())}, {int(full.max())}]", flush=True)
    print(f"[gen] unique codes: {int(full.unique().numel())}", flush=True)
    # Decode via Griffin-Lim to WAV
    out_wav = dmel.decode(full.unsqueeze(0))  # [1, samples]
    import torchaudio
    os.makedirs(args.out_dir, exist_ok=True)
    seed_wav = dmel.decode(seed.unsqueeze(0))
    full_wav = out_wav[0].float().cpu().unsqueeze(0)
    seed_wav = seed_wav[0].float().cpu().unsqueeze(0)
    torchaudio.save(os.path.join(args.out_dir, "seed.wav"),
                    seed_wav, DMelConfig().sample_rate)
    torchaudio.save(os.path.join(args.out_dir, "continuation.wav"),
                    full_wav, DMelConfig().sample_rate)
    print(f"[gen] saved seed.wav and continuation.wav in {args.out_dir}/",
          flush=True)


def cmd_roundtrip(args):
    """Real speech dMel round-trip via Griffin-Lim. The sanity check we
    couldn't do at cycle 125."""
    device = "cuda"
    dmel = DMel(DMelConfig(), device=device)
    print(f"[rt] fetching test clip from LibriTTS test...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = dmel_iterator(window_frames=args.window, device=device, data_cfg=data_cfg)
    codes = next(it)  # [T, C]
    print(f"[rt] codes shape: {tuple(codes.shape)}", flush=True)
    wav = dmel.decode(codes.unsqueeze(0))
    import torchaudio
    os.makedirs(args.out_dir, exist_ok=True)
    torchaudio.save(os.path.join(args.out_dir, "roundtrip.wav"),
                    wav[0].float().cpu().unsqueeze(0), DMelConfig().sample_rate)
    print(f"[rt] saved roundtrip.wav in {args.out_dir}/", flush=True)


def main():
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")

    p_eval = sub.add_parser("eval", help="top-k accuracy on held-out data")
    p_eval.add_argument("--ckpt", default="checkpoints/dmel_lm/ckpt.pt")
    p_eval.add_argument("--n-windows", type=int, default=32)

    p_gen = sub.add_parser("generate", help="continue from a seed clip")
    p_gen.add_argument("--ckpt", default="checkpoints/dmel_lm/ckpt.pt")
    p_gen.add_argument("--n-seed-frames", type=int, default=64)
    p_gen.add_argument("--n-new-frames", type=int, default=100)
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--greedy", action="store_true")
    p_gen.add_argument("--out-dir", default="checkpoints/dmel_lm/audio")

    p_rt = sub.add_parser("roundtrip", help="dMel encode/decode real speech")
    p_rt.add_argument("--window", type=int, default=400)
    p_rt.add_argument("--out-dir", default="checkpoints/dmel_lm/audio")

    args = p.parse_args()
    if args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "roundtrip":
        cmd_roundtrip(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
