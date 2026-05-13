"""Sweep model size for the micro-turn streaming budget.

We want to know: at what model size does the 200ms per-chunk budget start
to bind on an L40S? This drives our backbone choice. Sweeps over (dim, layers).
"""
from __future__ import annotations

import json
import sys

import torch

from microturn import run_bench


SWEEPS = [
    # (dim, layers, n_chunks, label)
    (256, 2, 50, "tiny-28M"),
    (512, 6, 50, "small-100M"),
    (768, 12, 50, "medium-400M"),
    (896, 24, 50, "qwen0.5b-like-700M"),
    (1024, 16, 50, "med-large-700M"),
    (1024, 24, 50, "large-1.0B"),
]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    results = []
    for (dim, layers, n_chunks, label) in SWEEPS:
        print(f"\n=== {label}: dim={dim} layers={layers} chunks={n_chunks} ===",
              flush=True)
        try:
            stats = run_bench(n_chunks=n_chunks, device=device,
                              model_dim=dim, model_layers=layers)
            stats["label"] = label
            stats["dim"] = dim
            stats["layers"] = layers
            results.append(stats)
            tag = "PASS" if stats["p90_ms"] < 200 else "OVER"
            print(f"  [{tag}] params={stats['param_count']/1e6:.1f}M  "
                  f"p90={stats['p90_ms']:.1f}ms  "
                  f"fwd={stats['forward_mean_ms']:.1f}ms  "
                  f"final_seq_len={stats['final_seq_len']}",
                  flush=True)
        except torch.cuda.OutOfMemoryError as e:
            print(f"  [OOM] dim={dim} layers={layers}: {e}", flush=True)
            results.append({"label": label, "error": "OOM", "dim": dim,
                           "layers": layers})
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [ERR] {type(e).__name__}: {e}", flush=True)
            results.append({"label": label, "error": str(e), "dim": dim,
                           "layers": layers})
            torch.cuda.empty_cache()

    print("\n=== SUMMARY ===")
    for r in results:
        if "error" in r:
            print(f"  {r['label']:24s}  ERROR: {r['error']}")
        else:
            tag = "OK " if r["p90_ms"] < 200 else "OUT"
            print(f"  [{tag}] {r['label']:24s}  params={r['param_count']/1e6:6.1f}M  "
                  f"p90={r['p90_ms']:6.1f}ms  fwd={r['forward_mean_ms']:6.1f}ms")
    print()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
