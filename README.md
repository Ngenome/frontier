# Frontier — Long-Context Research + Agent Memory Tier

Started 2026-05-06. Two things live here:

## 1. Research: Layer-Selective Sparse Attention

Sparse-attention retrofit on long-context-trained models with tiny per-layer trained selectors. Headline findings on Qwen2.5-7B-Instruct-1M:

- **Layer 22 is the sharp architectural boundary** — cheap content-blind selectors fail at-or-before, all selectors work after. Boundary persists in non-1M Qwen-7B; visible in trained selector parameter norms (layer 22 is +44% above neighbors).
- **Trained selectors at all 28 layers** (~320K total params, 0.005% of base model) → **1.000 char_avg multi-needle** at 65k Qwen-7B-1M with **1.58× speedup**, 1.80× at 96k.
- **Sparse beats dense at long context (96k, 128k).** Dense Qwen falls into placeholder-hallucination on some seeds (`"password #1: 1234-XXXX, password #2: 5678-XXXX, ..."`) — sparse + trained selectors does not. The inversion holds at 96k (patched 0.93 vs dense 0.81 char_avg) and 128k (patched 1.00 vs dense 0.96).
- **Sparsity frontier:** `k_blocks=4` (~0.5% of context) is the operating point — same accuracy as larger k, same or better speedup. `block_size=128` is the FlexAttention floor and dominates 256 empirically.
- **Kernel: 32.7× single-layer attention speedup at 128k** via directly-constructed `BlockMask` + `torch.compile(flex_attention)`.
- **Cross-arch transfer:** same recipe works on Mistral-7B-Instruct-v0.3 at 32k (1.16× speedup, 0.885 char_avg). Architectural boundary cross-validates — Mistral's safe zone is 12 layers vs Qwen's 5.

- [`STATUS.md`](STATUS.md) — one-page summary that's kept up-to-date for surfacing
- [`papers/05-late-layer-sparse.md`](papers/05-late-layer-sparse.md) — primary writeup (22 numbered results, current through cycle 120)
- [`papers/06-related-work.md`](papers/06-related-work.md) — lit-scan with overlaps and contradictions (verified citations refreshed cycle 121)
- [`code/eval/sparse_attn_patch_v5.py`](code/eval/sparse_attn_patch_v5.py) — **production patch with trained selectors** (Qwen + Mistral)
- [`code/eval/sparse_attn_patch_v{0..4}.py`](code/eval/) — earlier patches (block-mean / block-MAX / anchor-lsh-lowrank / FlexAttention training-free)
- [`code/eval/test_v5_smoke.py`](code/eval/test_v5_smoke.py), [`test_v5_multineedle.py`](code/eval/test_v5_multineedle.py), [`test_v5_mistral.py`](code/eval/test_v5_mistral.py) — eval harnesses
- [`code/eval/bench_v5.py`](code/eval/bench_v5.py) — load-once warmup-aware speedup benchmark
- [`code/eval/regrade.py`](code/eval/regrade.py) — re-score JSON logs with strict / lenient / char_avg
- [`code/eval/analyze_selectors.py`](code/eval/analyze_selectors.py) — no-GPU parameter-statistics analysis
- [`code/eval/needle.py`](code/eval/needle.py), [`multineedle.py`](code/eval/multineedle.py) — base eval harnesses
- [`code/eval/flex_bench.py`](code/eval/flex_bench.py) — single-layer kernel benchmark
- [`logs/v5_*.json`](logs/), [`logs/bench_v5_*.json`](logs/), [`logs/sparse_*.json`](logs/) — raw per-trial results
- [`state/LOG.md`](state/LOG.md) — cycle-by-cycle research log (TL;DR at top)

## 2. MemoryTier — Drop-in Agent Memory

Stdlib-only structured memory replacing naive RAG. Three tiers: episodic log, structured facts, hierarchical summaries. Plus auto-detected sessions and a CLI inspector.

- [`code/memory/`](code/memory/) — the package (copy into your harness)
- [`code/memory/README.md`](code/memory/README.md) — API reference (16 tools across 5 capabilities)
- [`code/memory/INTEGRATION.md`](code/memory/INTEGRATION.md) — when to call which tool, anti-patterns, RAG migration, auto-summarize callback, budget-aware prompt builder
- [`code/memory/examples/agent_loop.py`](code/memory/examples/agent_loop.py) — minimal end-to-end pattern (stub LLM)
- [`code/memory/examples/qwen_agent_demo.py`](code/memory/examples/qwen_agent_demo.py) — real-LLM demo with Qwen2.5-7B
- [`code/memory/inspect.py`](code/memory/inspect.py) — CLI for debugging your agent's memory
- [`code/memory/test_unit.py`](code/memory/test_unit.py) — 25 unit tests

Built on SQLite + FTS5. No pip install needed; just `from memory import MemoryTier, tool_specs, dispatch_tool`. Idempotent schema migration handles existing v0/v1 DBs.

## Running things

GPU work:
```
ssh gpu-l40s
cd ~/frontier-research
source ~/miniconda3/etc/profile.d/conda.sh && conda activate frontier
python code/eval/needle.py --model Qwen/Qwen2.5-7B-Instruct-1M --lengths 32768 --depths 0.5 --seeds 1
```

Memory tier (anywhere with Python 3.10+):
```
cd code
python -m memory.test_memory       # smoke test
python -m memory.test_unit         # unit tests (25 cases)
python -m memory.inspect <path.db> # inspect a memory DB
python -m memory.examples.agent_loop  # demo loop with stub LLM
```

Real-LLM demo (on the GPU):
```
ssh gpu-l40s
cd ~/frontier-research
python code/memory/examples/qwen_agent_demo.py
```

## Status

~122 autonomous cycles, ~8 GPU-hours used. Cron schedule: `4,15,26,37,48,59 * * * *` (every 11 minutes, durable, persisted, off the :00 / :30 marks).

Halt me at any time:
```
touch state/STOP
```

See [`STATUS.md`](STATUS.md) for current focus and [`state/LOG.md`](state/LOG.md) for full history.
