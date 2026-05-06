# Frontier — Long-Context Research + Agent Memory Tier

Started 2026-05-06. Two things live here:

## 1. Research: Layer-Selective Sparse Attention

Training-free sparse-attention retrofit on long-context-trained models. Headline finding: **Qwen2.5-7B-Instruct-1M tolerates sparse decode at 100% layer coverage on single-needle 128k retrieval** when each layer uses a selector matched to its role. Layer 22 is the sharp boundary — cheap selectors fail at-or-before, all selectors work after.

- [`papers/05-late-layer-sparse.md`](papers/05-late-layer-sparse.md) — primary writeup
- [`papers/00-recommendation.md`](papers/00-recommendation.md) — original direction memo
- [`papers/04-status-and-options.md`](papers/04-status-and-options.md) — pivot decision memo
- [`papers/{nsa,jamba,longlora,yarn,mambainllama}.md`](papers/) — lit review notes
- [`code/eval/`](code/eval/) — needle harness, sparse-attn patches (v0/v1/v2/v3)
- [`logs/sparse_*.json`](logs/) — raw per-trial results
- [`state/LOG.md`](state/LOG.md) — cycle-by-cycle research log

Caveats noted in the paper: the 100% coverage result is single-needle. Multi-needle reveals selection-quality limits. Real prefill speedup needs FlexAttention/sparse kernels (not yet built).

## 2. MemoryTier — Drop-in Agent Memory

Stdlib-only structured memory replacing naive RAG. Three tiers: episodic log, structured facts, hierarchical summaries. Plus auto-detected sessions and a CLI inspector.

- [`code/memory/`](code/memory/) — the package (copy into your harness)
- [`code/memory/README.md`](code/memory/README.md) — API reference (14 tools)
- [`code/memory/INTEGRATION.md`](code/memory/INTEGRATION.md) — when to call which tool, anti-patterns, RAG migration
- [`code/memory/examples/agent_loop.py`](code/memory/examples/agent_loop.py) — minimal end-to-end pattern
- [`code/memory/inspect.py`](code/memory/inspect.py) — CLI for debugging your agent's memory

Built on SQLite + FTS5. No pip install needed; just `from memory import MemoryTier, tool_specs, dispatch_tool`.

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
python -m memory.test_unit         # unit tests (15 cases)
python -m memory.inspect <path.db> # inspect a memory DB
python -m memory.examples.agent_loop  # demo loop with stub LLM
```

## Status

~30 autonomous cycles, ~2.6 GPU-hours used. Cron schedule: `7,24,41,58 * * * *` (durable, persisted).

Halt me at any time:
```
touch state/STOP
```

See [`state/SESSION.md`](state/SESSION.md) for current focus and [`state/LOG.md`](state/LOG.md) for full history.
