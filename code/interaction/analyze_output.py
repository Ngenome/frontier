"""Sanity check: is v3's output speech-like or just structured noise?

Compares the statistical fingerprint of v3-generated dMel codes against
real LibriTTS dMel codes. If the model has learned speech structure, the
generated codes should match real codes on these moments:
  - per-channel code distribution (which intensity bins are used)
  - frame-to-frame transition entropy (speech has limited rate of change)
  - top-10% concentration (real speech concentrates energy in few mel
    channels per frame)
  - silent-frame fraction (real speech has silence)

If v3's output is degenerate (e.g., a single code repeated, or uniformly
random), this catches it. If output passes, it's genuinely speech-like
at the spectrogram level (independent of vocoder quality).
"""
from __future__ import annotations

import json
import os
import sys

import torch

from dmel import DMel, DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from test_dmel_lm_v3 import load_v3, generate_v3


def code_statistics(codes: torch.Tensor) -> dict:
    """codes: [T, C] int — compute distributional fingerprint.

    Returns a dict of per-clip statistics:
      - mean_code, std_code: bulk intensity profile
      - bin_entropy: entropy of the marginal code distribution (lower = more
        peaked, higher = more uniform). Real speech: ~4-5 nats. Random uniform:
        log(80) = 4.38 nats. A degenerate model (single code): ~0.
      - frame_delta_mean: mean |code[t+1] - code[t]| averaged over channels
        and frames. Real speech: 5-10. Random: ~27. Static: ~0.
      - low_energy_frame_frac: fraction of frames where mean code < 20
        (silence-like). Real speech: 0.1-0.4 typically. Generated noise: low.
      - top_channel_concentration: fraction of total energy in top 10% of
        channels per frame, averaged. Speech: high (formants). Noise: low.
    """
    codes_f = codes.float()
    # 1. Bulk
    mean_code = float(codes_f.mean())
    std_code = float(codes_f.std())
    # 2. Bin entropy of marginal
    counts = torch.zeros(80)
    for v in codes_f.flatten().long().tolist():
        if 0 <= v < 80:
            counts[v] += 1
    probs = counts / counts.sum().clamp_min(1)
    bin_entropy = float(-(probs * (probs + 1e-12).log()).sum())
    # 3. Frame-to-frame delta
    deltas = (codes_f[1:] - codes_f[:-1]).abs().mean()
    frame_delta_mean = float(deltas)
    # 4. Low-energy frames
    frame_mean = codes_f.mean(dim=-1)
    low_energy_frame_frac = float((frame_mean < 20).float().mean())
    # 5. Top-10% channel concentration: for each frame, top-8 channels' sum / total
    sorted_per_frame, _ = codes_f.sort(dim=-1, descending=True)
    top8_sum = sorted_per_frame[:, :8].sum(dim=-1)
    total = codes_f.sum(dim=-1).clamp_min(1)
    top_channel_concentration = float((top8_sum / total).mean())
    return {
        "mean_code": mean_code,
        "std_code": std_code,
        "bin_entropy": bin_entropy,
        "frame_delta_mean": frame_delta_mean,
        "low_energy_frame_frac": low_energy_frame_frac,
        "top_channel_concentration": top_channel_concentration,
        "shape": list(codes.shape),
    }


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v3/ckpt.pt"
    n_clips = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    print(f"[analyze] device={device}  ckpt={ckpt}  n_clips={n_clips}",
          flush=True)

    # Load model + dmel_cfg
    model, train_cfg, dmel_cfg, _ = load_v3(ckpt, device)

    # 1. Real LibriTTS reference distribution
    print(f"[analyze] collecting {n_clips} real LibriTTS windows...",
          flush=True)
    it = dmel_iterator(window_frames=train_cfg.window, device=device,
                       dmel_cfg=dmel_cfg,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    real_clips = []
    for i, codes in enumerate(it):
        if i >= n_clips:
            break
        real_clips.append(codes.cpu())
    real_stats = []
    for c in real_clips:
        real_stats.append(code_statistics(c))

    def agg(stats_list, key):
        vals = [s[key] for s in stats_list]
        t = torch.tensor(vals)
        return float(t.mean()), float(t.std())

    print(f"\n[analyze] === REAL LibriTTS (n={n_clips}) ===", flush=True)
    for key in ["mean_code", "std_code", "bin_entropy", "frame_delta_mean",
                "low_energy_frame_frac", "top_channel_concentration"]:
        m, s = agg(real_stats, key)
        print(f"  {key:30s}  {m:8.3f}  ± {s:.3f}", flush=True)

    # 2. v3 unconditional generations (from a single real-frame seed)
    print(f"\n[analyze] generating {n_clips} v3 continuations from real seeds...",
          flush=True)
    gen_stats = []
    n_seed_frames = 20
    n_new_frames = train_cfg.window - n_seed_frames  # match real-clip length
    for i, seed_clip in enumerate(real_clips):
        seed = seed_clip[:n_seed_frames].to(device)
        full = generate_v3(model, train_cfg, seed,
                           n_new_frames=n_new_frames,
                           temperature=0.8, greedy=False, device=device)
        # Use only the GENERATED portion for stats
        gen_only = full[n_seed_frames:].cpu()
        gen_stats.append(code_statistics(gen_only))

    print(f"\n[analyze] === v3 GENERATED (n={n_clips}, T=0.8, gen-only) ===",
          flush=True)
    for key in ["mean_code", "std_code", "bin_entropy", "frame_delta_mean",
                "low_energy_frame_frac", "top_channel_concentration"]:
        m, s = agg(gen_stats, key)
        rm, rs = agg(real_stats, key)
        diff = m - rm
        # As a fraction of real's std (z-score)
        z = diff / max(rs, 1e-6)
        flag = "OK " if abs(z) < 1.5 else "OFF"
        print(f"  [{flag}] {key:30s}  {m:8.3f}  ± {s:.3f}"
              f"  (vs real: {rm:8.3f}, Δ={diff:+.3f}, z={z:+.2f})",
              flush=True)

    # 3. Random baseline (uniform codes) for context
    print(f"\n[analyze] === RANDOM UNIFORM baseline ===", flush=True)
    random_codes = torch.randint(0, 80, real_clips[0].shape)
    rand_stat = code_statistics(random_codes)
    for key in ["mean_code", "std_code", "bin_entropy", "frame_delta_mean",
                "low_energy_frame_frac", "top_channel_concentration"]:
        print(f"  {key:30s}  {rand_stat[key]:8.3f}", flush=True)

    # 4. Verdict
    print(f"\n[analyze] === Verdict ===", flush=True)
    keys_to_judge = ["bin_entropy", "frame_delta_mean", "low_energy_frame_frac",
                     "top_channel_concentration"]
    n_match = 0
    for key in keys_to_judge:
        m, _ = agg(gen_stats, key)
        rm, rs = agg(real_stats, key)
        if abs(m - rm) <= 1.5 * rs:
            n_match += 1
    print(f"  {n_match}/{len(keys_to_judge)} fingerprint moments match real speech",
          flush=True)
    if n_match >= 3:
        print(f"  Model output is statistically speech-like.", flush=True)
    elif n_match >= 2:
        print(f"  Mixed: model is closer to speech than noise but with quirks.",
              flush=True)
    else:
        print(f"  WARNING: output looks like noise/degenerate. Check generation.",
              flush=True)

    # Save full json
    out = {"real": real_stats, "generated": gen_stats, "random": rand_stat}
    out_path = os.path.join(os.path.dirname(ckpt), "output_stats.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[analyze] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
