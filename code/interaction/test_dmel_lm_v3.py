"""Test harness for v3 dMel-LM — native HiFi-GAN decode (no interpolation).

v3 was trained with hop=256, win=1024, slaney norm — the same mel-spec
config HiFi-GAN expects. So we can decode model outputs directly through
HiFi-GAN without the lossy frame interpolation step from cycle 138.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from train_dmel_lm import DMelLM, loss_fn
from train_dmel_lm_v3 import TrainV3Config
from hifigan_ceiling import load_hifigan, HiFiGanMelConfig


def load_v3(ckpt_path: str, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainV3Config(**ckpt["cfg"])
    dmel_cfg = DMelConfig(**ckpt["dmel_cfg"])
    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, dmel_cfg, ckpt.get("log", {})


@torch.no_grad()
def generate_v3(model, cfg, seed_codes, n_new_frames, temperature=1.0,
                greedy=True, device="cuda"):
    out = seed_codes.clone()
    for _ in range(n_new_frames):
        ctx = out[-cfg.window + 1:].unsqueeze(0)
        logits = model(ctx)
        last = logits[0, -1, :, :]
        if greedy:
            nxt = last.argmax(dim=-1)
        else:
            probs = F.softmax(last.float() / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out = torch.cat([out, nxt.unsqueeze(0)], dim=0)
    return out


def dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg):
    """v3 codes → ln(amplitude-mel) directly (no interpolation).
    v3 was trained with hop=256, slaney, power=1 — matching HiFi-GAN
    exactly. The only conversion needed is dequantization + dB→ln.
    """
    normed = codes.float() / (dmel_cfg.n_bins - 1)
    log_mel_db = normed * (dmel_cfg.db_max - dmel_cfg.db_min) + dmel_cfg.db_min
    # dmel.encode computes 10*log10(mel) regardless of power. With power=1
    # the mel is amplitude-mel, so our "dB" value = 10*log10(amp).
    # HiFi-GAN expects ln(amp), so ln(amp) = our_db * ln(10) / 10.
    log_mel_ln = log_mel_db * (torch.log(torch.tensor(10.0)) / 10.0)
    return log_mel_ln.transpose(0, 1).unsqueeze(0)  # [1, n_mels, T]


@torch.no_grad()
def eval_topk_v3(model, cfg, dmel_cfg, device, n_windows=16, ks=(1, 5, 10)):
    print(f"[eval-v3] collecting {n_windows} held-out windows...", flush=True)
    data_cfg = LibriTTSConfig(split="train.clean.360")
    it = dmel_iterator(window_frames=cfg.window, device=device,
                       dmel_cfg=dmel_cfg, data_cfg=data_cfg)
    correct = {k: 0 for k in ks}
    total = 0
    for i, codes in enumerate(it):
        if i >= n_windows:
            break
        batch = codes.unsqueeze(0)
        logits = model(batch)
        pred = logits[0, :-1, :, :]
        tgt = codes[1:]
        for k in ks:
            topk = pred.topk(k, dim=-1).indices
            match = (topk == tgt.unsqueeze(-1)).any(dim=-1)
            correct[k] += int(match.sum().item())
        total += tgt.numel()
    return {f"top{k}_acc": correct[k] / total for k in ks} | {
        "uniform_baseline_top1": 1 / 80, "n_predictions": total
    }


def cmd_eval(args):
    device = "cuda"
    model, cfg, dmel_cfg, log = load_v3(args.ckpt, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[eval-v3] {n_params/1e6:.1f}M params, hop={dmel_cfg.hop_length}",
          flush=True)
    if log:
        steps = log.get("steps", [])
        losses = log.get("loss", [])
        if steps:
            print(f"[eval-v3] training: {steps[-1]} steps, "
                  f"initial={losses[0]:.3f}, final={losses[-1]:.3f}",
                  flush=True)
    metrics = eval_topk_v3(model, cfg, dmel_cfg, device,
                            n_windows=args.n_windows)
    print(f"[eval-v3] {metrics}", flush=True)
    print(f"[eval-v3] top-1 / uniform: {metrics['top1_acc'] / (1/80):.1f}x",
          flush=True)


def cmd_generate(args):
    device = "cuda"
    model, cfg, dmel_cfg, _ = load_v3(args.ckpt, device)
    print(f"[gen-v3] loaded model, hop={dmel_cfg.hop_length} "
          f"window={cfg.window} frames", flush=True)

    # Seed
    print(f"[gen-v3] fetching seed from LibriTTS test...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = dmel_iterator(window_frames=cfg.window, device=device,
                       dmel_cfg=dmel_cfg, data_cfg=data_cfg)
    seed_codes = next(it)
    n_seed = args.n_seed_frames
    seed = seed_codes[:n_seed]
    seed_s = n_seed * dmel_cfg.hop_length / dmel_cfg.sample_rate
    print(f"[gen-v3] seed: {n_seed} frames ({seed_s:.2f}s)", flush=True)

    # Generate
    new_s = args.n_new_frames * dmel_cfg.hop_length / dmel_cfg.sample_rate
    print(f"[gen-v3] generating {args.n_new_frames} frames ({new_s:.2f}s)  "
          f"greedy={args.greedy}  temp={args.temperature}...",
          flush=True)
    full = generate_v3(model, cfg, seed, n_new_frames=args.n_new_frames,
                       temperature=args.temperature, greedy=args.greedy,
                       device=device)
    print(f"[gen-v3] output: {tuple(full.shape)} "
          f"codes [{int(full.min())},{int(full.max())}]  "
          f"unique={int(full.unique().numel())}", flush=True)

    # Decode via HiFi-GAN (native — no interpolation!)
    vocoder = load_hifigan(device)
    log_mel = dmel_codes_to_hifigan_ln_mel(full, dmel_cfg)
    print(f"[gen-v3] mel shape for HiFi-GAN: {tuple(log_mel.shape)}", flush=True)
    with torch.no_grad():
        wav = vocoder.decode_batch(log_mel.squeeze(0))
    if wav.dim() == 3:
        wav = wav.squeeze(1)
    seed_log_mel = dmel_codes_to_hifigan_ln_mel(seed, dmel_cfg)
    with torch.no_grad():
        seed_wav = vocoder.decode_batch(seed_log_mel.squeeze(0))
    if seed_wav.dim() == 3:
        seed_wav = seed_wav.squeeze(1)

    os.makedirs(args.out_dir, exist_ok=True)
    torchaudio.save(os.path.join(args.out_dir, "seed.wav"),
                    seed_wav.cpu().float(), dmel_cfg.sample_rate)
    torchaudio.save(os.path.join(args.out_dir, "continuation.wav"),
                    wav.cpu().float(), dmel_cfg.sample_rate)

    # Also: Griffin-Lim baseline for direct comparison
    dmel = DMel(dmel_cfg, device=device)
    gl_wav = dmel.decode(full.unsqueeze(0))
    torchaudio.save(os.path.join(args.out_dir, "continuation_griffinlim.wav"),
                    gl_wav.cpu().float(), dmel_cfg.sample_rate)
    print(f"[gen-v3] saved 3 wavs in {args.out_dir}/:", flush=True)
    print(f"  seed.wav                  = real seed via HiFi-GAN", flush=True)
    print(f"  continuation.wav          = seed + model gen via HiFi-GAN "
          f"(NATIVE, no interp)", flush=True)
    print(f"  continuation_griffinlim.wav = same via Griffin-Lim",
          flush=True)


def main():
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--ckpt", default="checkpoints/dmel_lm_v3/ckpt.pt")
    p_eval.add_argument("--n-windows", type=int, default=16)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--ckpt", default="checkpoints/dmel_lm_v3/ckpt.pt")
    p_gen.add_argument("--n-seed-frames", type=int, default=40)  # ~0.64s
    p_gen.add_argument("--n-new-frames", type=int, default=125)  # ~2s
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--greedy", action="store_true")
    p_gen.add_argument("--out-dir", default="checkpoints/dmel_lm_v3/audio")

    args = p.parse_args()
    if args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
