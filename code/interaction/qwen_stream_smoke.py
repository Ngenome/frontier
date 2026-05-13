"""Smoke test: does Qwen2.5-0.5B-Instruct support our streaming KV pattern?

The micro-turn architecture wants to call `model.forward(new_tokens=[44 toks],
past_key_values=growing_cache)` at 200ms cadence. HF transformers supports this
via `past_key_values` (now usually wrapped in `DynamicCache`). This script
verifies the pattern works on a real backbone and measures per-chunk latency
at sequence lengths matching our stub-model long-session test.

Pass criterion: p90 per-chunk latency < 200 ms at sequence lengths up to ~50k
tokens (~240 s of audio).
"""
from __future__ import annotations

import gc
import json
import sys
import time

import torch

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
N_TOKENS_PER_CHUNK = 44  # matches ARCHITECTURE.md depth-head form


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n_chunks_max = int(sys.argv[2]) if len(sys.argv) > 2 else 600

    print(f"[qwen-stream] device={device} n_chunks_max={n_chunks_max}", flush=True)
    print(f"[qwen-stream] loading {MODEL_ID}...", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16
    ).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[qwen-stream] loaded. params={n_params/1e6:.1f}M  vocab={model.config.vocab_size}",
          flush=True)
    print(f"[qwen-stream] hidden_size={model.config.hidden_size}  "
          f"layers={model.config.num_hidden_layers}  "
          f"heads={model.config.num_attention_heads}  "
          f"kv_heads={model.config.num_key_value_heads}", flush=True)

    # Use a single arbitrary token id in-vocab as the placeholder "frame token".
    # The real implementation extends the vocab; for this smoke test we just want
    # to drive the model with the streaming cadence and measure latency.
    dummy_tok_id = 0  # in-vocab

    results = []
    for target_chunks in [50, 200, 600, 1200]:
        if target_chunks > n_chunks_max:
            continue
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Reset KV cache by re-running from BOS
        from transformers.cache_utils import DynamicCache
        kv = DynamicCache()
        # Seed with one BOS to start the cache
        seed = torch.tensor([[tok.bos_token_id or 0]], device=device)
        with torch.no_grad():
            out = model(input_ids=seed, past_key_values=kv, use_cache=True)
            kv = out.past_key_values

        warmup = 3
        times = []
        for i in range(target_chunks + warmup):
            new_tokens = torch.full(
                (1, N_TOKENS_PER_CHUNK), dummy_tok_id,
                dtype=torch.long, device=device,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(input_ids=new_tokens, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            if device == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            if i >= warmup:
                times.append(dt)

        tt = torch.tensor(times)
        try:
            final_seq = kv.get_seq_length()
        except Exception:
            final_seq = (target_chunks + warmup) * N_TOKENS_PER_CHUNK + 1
        audio_s = target_chunks * 0.2
        r = {
            "n_chunks": target_chunks,
            "audio_s": audio_s,
            "final_seq_len": int(final_seq),
            "mean_ms": float(tt.mean()),
            "median_ms": float(tt.median()),
            "p90_ms": float(tt.quantile(0.9)),
            "p99_ms": float(tt.quantile(0.99)),
            "max_ms": float(tt.max()),
        }
        flag = "OK " if r["p90_ms"] < 200 else "OUT"
        print(f"[{flag}] n={target_chunks:4d}  audio={audio_s:5.0f}s  "
              f"seq={r['final_seq_len']:6d}  "
              f"mean={r['mean_ms']:6.1f}ms  p90={r['p90_ms']:6.1f}ms  "
              f"max={r['max_ms']:6.1f}ms",
              flush=True)
        results.append(r)

        del kv
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
