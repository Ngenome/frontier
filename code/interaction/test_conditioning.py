"""Diagnostic: does v3 actually condition on context?

The hypothesis we want to verify: the model's next-frame predictions
depend non-trivially on the preceding frames, not just on the marginal
dMel-code distribution it learned.

Test design: split a real LibriTTS clip into [seed, target]. Compute
the model's average per-token cross-entropy on `target` under three
priors:

  1. Real seed   — the actual preceding audio
  2. Shuffled seed — codes drawn (with replacement) from a different
                     real clip, same length as the real seed
  3. Silence seed — all-zero codes (lowest-energy mel bins)
  4. Random seed  — uniformly random codes in [0, 80)

If conditioning works, we expect:
  loss(real_seed) < loss(shuffled_seed) ≈ loss(random_seed) < loss(silence_seed)

If the model ignores context (pure LM), all four losses will be similar
(because the model's predictions are independent of seed content).

We run this over N clips and report aggregate per-seed losses.
"""
from __future__ import annotations

import json
import sys

import torch
import torch.nn.functional as F

from dmel import DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from test_dmel_lm_v3 import load_v3
from train_dmel_lm import DMelLM  # for type hint


@torch.no_grad()
def loss_given_seed(model, train_cfg, seed_codes, target_codes):
    """Compute mean per-token CE on target_codes when prepended by seed_codes.
    seed_codes: [Ts, C], target_codes: [Tt, C]. Returns float."""
    full = torch.cat([seed_codes, target_codes], dim=0)
    # Truncate to model window
    full = full[-train_cfg.window:]
    logits = model(full.unsqueeze(0))  # [1, T, C, V]
    # Predict target[t] from logits at position seed_len + t - 1.
    # In `full`, target starts at position `len(full) - Tt`. We want logits
    # at positions [len(full)-Tt-1 ... len(full)-2] to predict target tokens.
    Tt = target_codes.size(0)
    pred = logits[0, -Tt - 1 : -1, :, :]  # [Tt, C, V]
    if pred.size(0) < Tt:
        # If seed truncated to fit window, target may have been clipped
        Tt = pred.size(0)
        target_codes = target_codes[:Tt]
    pred = pred.reshape(-1, pred.size(-1))
    tgt = target_codes.reshape(-1).to(pred.device)
    loss = F.cross_entropy(pred, tgt)
    return float(loss)


def make_shuffled_seed(real_seed: torch.Tensor, other_clip: torch.Tensor):
    """Sample seed-length codes from a different real clip. Per-channel
    independent draws so we destroy the temporal correlation but keep the
    per-channel marginal."""
    Ts, C = real_seed.shape
    # Use other_clip's codes drawn at random temporal positions
    n_other = other_clip.size(0)
    idx = torch.randint(0, n_other, (Ts,))
    return other_clip[idx]


def make_silence_seed(real_seed: torch.Tensor):
    """All-zero codes (lowest dMel intensity bin)."""
    return torch.zeros_like(real_seed)


def make_random_seed(real_seed: torch.Tensor):
    """Uniform random codes in [0, 80)."""
    return torch.randint(0, 80, real_seed.shape, dtype=real_seed.dtype)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v3/ckpt.pt"
    n_clips = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    print(f"[cond] device={device}  ckpt={ckpt}  n_clips={n_clips}",
          flush=True)
    model, train_cfg, dmel_cfg, _ = load_v3(ckpt, device)

    # Collect real clips (must be >= train_cfg.window in length)
    print(f"[cond] collecting {n_clips} real test clips...", flush=True)
    it = dmel_iterator(window_frames=train_cfg.window, device=device,
                       dmel_cfg=dmel_cfg,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    clips = []
    for i, codes in enumerate(it):
        if i >= n_clips + 1:  # +1 so we always have an "other clip"
            break
        clips.append(codes)

    # Split each clip into seed (first half) and target (second half).
    Ts = train_cfg.window // 2
    Tt = train_cfg.window - Ts

    losses = {"real": [], "shuffled_from_other": [], "silence": [], "random": []}

    for i in range(min(n_clips, len(clips))):
        clip = clips[i]
        seed = clip[:Ts]
        target = clip[Ts:]

        # Real seed
        l_real = loss_given_seed(model, train_cfg, seed, target)
        # Shuffled seed (from a different clip)
        other = clips[(i + 1) % len(clips)]
        shuf = make_shuffled_seed(seed, other)
        l_shuf = loss_given_seed(model, train_cfg, shuf, target)
        # Silence seed
        sil = make_silence_seed(seed)
        l_sil = loss_given_seed(model, train_cfg, sil, target)
        # Random seed
        rnd = make_random_seed(seed).to(seed.device)
        l_rnd = loss_given_seed(model, train_cfg, rnd, target)

        losses["real"].append(l_real)
        losses["shuffled_from_other"].append(l_shuf)
        losses["silence"].append(l_sil)
        losses["random"].append(l_rnd)

        if i < 4 or i == n_clips - 1:
            print(f"[cond] clip {i:2d}  real={l_real:.4f}  "
                  f"shuf={l_shuf:.4f}  sil={l_sil:.4f}  rnd={l_rnd:.4f}",
                  flush=True)

    print(f"\n[cond] === Aggregate (n={len(losses['real'])}) ===", flush=True)
    for k in ["real", "shuffled_from_other", "silence", "random"]:
        t = torch.tensor(losses[k])
        print(f"  {k:24s}  mean={float(t.mean()):.4f}  "
              f"std={float(t.std()):.4f}  "
              f"median={float(t.median()):.4f}", flush=True)

    real_mean = float(torch.tensor(losses["real"]).mean())
    shuf_mean = float(torch.tensor(losses["shuffled_from_other"]).mean())
    sil_mean = float(torch.tensor(losses["silence"]).mean())
    rnd_mean = float(torch.tensor(losses["random"]).mean())

    print(f"\n[cond] === Verdict ===", flush=True)
    delta_shuf = shuf_mean - real_mean
    delta_sil = sil_mean - real_mean
    delta_rnd = rnd_mean - real_mean
    print(f"  loss(shuffled) - loss(real) = {delta_shuf:+.4f}", flush=True)
    print(f"  loss(silence)  - loss(real) = {delta_sil:+.4f}", flush=True)
    print(f"  loss(random)   - loss(real) = {delta_rnd:+.4f}", flush=True)
    # We expect each Δ to be > 0 if conditioning works.
    # Significant if > 0.05 nats (≈ 5% relative difference at loss ~1.4).
    THRESHOLD = 0.05
    if (delta_shuf > THRESHOLD) and (delta_sil > THRESHOLD) and (delta_rnd > THRESHOLD):
        print(f"  CONDITIONING WORKS: real seed yields lower loss than all alternatives "
              f"by > {THRESHOLD:.2f} nats.", flush=True)
    elif (delta_shuf > 0) and (delta_sil > 0) and (delta_rnd > 0):
        print(f"  WEAK CONDITIONING: real seed wins on all three but margin "
              f"< {THRESHOLD:.2f} nats. Model uses context only mildly.", flush=True)
    else:
        print(f"  NO CONDITIONING: at least one alternative seed gives lower "
              f"loss than real. Model is mostly an unconditional LM.", flush=True)


if __name__ == "__main__":
    main()
