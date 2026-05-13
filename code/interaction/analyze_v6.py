"""Cycle-141 speech-likeness diagnostic, but for v6.

Compares v6's generated dMel codes against real LibriTTS codes on 4 moments
(bin entropy, frame delta, top-channel concentration, low-energy fraction).
Direct A/B with v3's results from cycle 141.
"""
from __future__ import annotations

import sys

import torch

from dmel import DMelConfig
from data_libritts_aligned import aligned_text_audio_iterator
from data_libritts import LibriTTSConfig
from generate_v6 import load_v6, generate_v6
from analyze_output import code_statistics


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v6/ckpt.pt"
    n_clips = int(sys.argv[3]) if len(sys.argv) > 3 else 6

    print(f"[a-v6] device={device}  ckpt={ckpt}  n_clips={n_clips}",
          flush=True)
    model, cfg, dmel_cfg = load_v6(ckpt, device)

    print(f"[a-v6] collecting {n_clips} aligned LibriTTS test clips...",
          flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = aligned_text_audio_iterator(window_frames=cfg.window, device=device,
                                      dmel_cfg=dmel_cfg, data_cfg=data_cfg,
                                      progress_every=2)
    pairs = []
    for i, (a, t) in enumerate(it):
        if i >= n_clips:
            break
        pairs.append((a.cpu(), t.cpu()))

    real_stats = [code_statistics(a) for a, _ in pairs]

    def agg(stats_list, key):
        vals = [s[key] for s in stats_list]
        t = torch.tensor(vals)
        return float(t.mean()), float(t.std())

    print(f"\n[a-v6] === REAL LibriTTS (n={n_clips}) ===", flush=True)
    for key in ["mean_code", "std_code", "bin_entropy", "frame_delta_mean",
                "low_energy_frame_frac", "top_channel_concentration"]:
        m, s = agg(real_stats, key)
        print(f"  {key:30s}  {m:8.3f}  ± {s:.3f}", flush=True)

    # Generate from each seed
    print(f"\n[a-v6] generating {n_clips} v6 continuations...", flush=True)
    gen_stats = []
    n_seed_frames = 20
    n_new_frames = cfg.window - n_seed_frames
    for i, (a_clip, t_clip) in enumerate(pairs):
        seed_a = a_clip[:n_seed_frames].to(device)
        seed_t = t_clip[:n_seed_frames].to(device)
        full_a, _ = generate_v6(model, cfg, seed_a, seed_t,
                                  n_new_frames=n_new_frames,
                                  temperature=0.8, device=device)
        gen_only = full_a[n_seed_frames:].cpu()
        gen_stats.append(code_statistics(gen_only))

    print(f"\n[a-v6] === v6 GENERATED (n={n_clips}) ===", flush=True)
    n_match = 0
    keys_to_judge = ["bin_entropy", "frame_delta_mean", "low_energy_frame_frac",
                     "top_channel_concentration"]
    for key in keys_to_judge:
        m, s = agg(gen_stats, key)
        rm, rs = agg(real_stats, key)
        z = (m - rm) / max(rs, 1e-6)
        flag = "OK " if abs(z) < 1.5 else "OFF"
        match = abs(m - rm) <= 1.5 * rs
        if match:
            n_match += 1
        print(f"  [{flag}] {key:30s}  {m:8.3f}  vs real {rm:8.3f}  z={z:+.2f}",
              flush=True)
    print(f"\n[a-v6] {n_match}/{len(keys_to_judge)} fingerprint moments match real speech",
          flush=True)
    print(f"  v3 reference: 4/4 (cycle 141)", flush=True)


if __name__ == "__main__":
    main()
