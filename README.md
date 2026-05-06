# Frontier — Long-Context Research + Agent Memory Tier

Started 2026-05-06. Two things live here:

## 1. Research: Layer-Selective Sparse Attention

Training-free sparse-attention retrofit on long-context-trained models. Headline findings on Qwen2.5-7B-Instruct-1M:
- **100% layer coverage at decode** preserves single-needle accuracy at 128k when each layer uses a selector matched to its role.
- **Layer 22 is the sharp boundary**: cheap selectors (anchor / lsh / mean) fail at-or-before, all selectors work after.
- **Kernel: 32.7× single-layer speedup at 128k** via directly-constructed `BlockMask` + `torch.compile(flex_attention)`.
- **End-to-end: 1.70× wall-clock speedup at 65k** with full single-needle accuracy preserved.
- Multi-needle reveals selection-quality cost; eval is also brittle at this length.

- [`papers/05-late-layer-sparse.md`](papers/05-late-layer-sparse.md) — primary writeup (clean draft)
- [`papers/00-recommendation.md`](papers/00-recommendation.md) — original direction memo
- [`papers/04-status-and-options.md`](papers/04-status-and-options.md) — earlier pivot decision memo
- [`papers/{nsa,jamba,longlora,yarn,mambainllama}.md`](papers/) — lit review notes
- [`code/eval/sparse_attn_patch.py`](code/eval/sparse_attn_patch.py) — block-mean (v0/v1)
- [`code/eval/sparse_attn_patch_v2.py`](code/eval/sparse_attn_patch_v2.py) — block-MAX control
- [`code/eval/sparse_attn_patch_v3.py`](code/eval/sparse_attn_patch_v3.py) — anchor / lsh / lowrank
- [`code/eval/sparse_attn_patch_v4.py`](code/eval/sparse_attn_patch_v4.py) — FlexAttention sparse prefill
- [`code/eval/flex_bench.py`](code/eval/flex_bench.py) — single-layer kernel benchmark
- [`code/eval/needle.py`](code/eval/needle.py), [`multineedle.py`](code/eval/multineedle.py) — eval harnesses
- [`logs/sparse_*.json`](logs/) — raw per-trial results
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

~40 autonomous cycles, ~3.4 GPU-hours used. Cron schedule: `7,24,41,58 * * * *` (durable, persisted).

Halt me at any time:
```
touch state/STOP
```

See [`state/SESSION.md`](state/SESSION.md) for current focus and [`state/LOG.md`](state/LOG.md) for full history.
