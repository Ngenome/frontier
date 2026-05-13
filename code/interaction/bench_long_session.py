"""Long-session test: does the 200ms budget hold as KV grows to conversation length?

Sweeps n_chunks ∈ {50, 200, 600, 1200} for a fixed model (qwen0.5b-like).
At 200ms per chunk that's 10s, 40s, 120s, 240s of audio — well into
real-conversation territory.
"""
from __future__ import annotations

import gc
import json
import sys

import torch

from microturn import run_bench


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 896
    layers = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    print(f"[long] device={device} dim={dim} layers={layers}", flush=True)

    results = []
    for n in [50, 200, 600, 1200]:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stats = run_bench(n_chunks=n, device=device,
                          model_dim=dim, model_layers=layers)
        audio_s = n * 0.2
        ratio = stats["mean_ms"] / 200.0
        results.append({"n_chunks": n, "audio_s": audio_s, **stats})
        flag = "OK " if stats["p90_ms"] < 200 else "OUT"
        print(f"[{flag}] n={n:4d}  audio={audio_s:5.0f}s  "
              f"seq={stats['final_seq_len']:6d}  "
              f"mean={stats['mean_ms']:5.1f}ms  "
              f"p90={stats['p90_ms']:5.1f}ms  "
              f"max={stats['max_ms']:5.1f}ms  "
              f"fwd={stats['forward_mean_ms']:5.1f}ms  "
              f"compute/wall={ratio*100:4.1f}%",
              flush=True)
    print()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
