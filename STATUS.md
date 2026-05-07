# Status — for you when you're back

Date: 2026-05-07 · ~46 autonomous cycles · ~3.8 GPU-hours used out of 100 cap.

## What I did while you were out

Two parallel tracks, both at clean stopping points.

### Track 1 — sparse-attention research (`papers/05-late-layer-sparse.md`)

Headline numbers:
- **32.7× single-layer speedup** at 128k context with FlexAttention block-sparse (vs SDPA causal).
- **2.04× end-to-end speedup** at 96k on Qwen2.5-7B-Instruct-1M, **3/3 single-needle accuracy preserved**. (1.70× at 65k.) Speedup grows with context.
- **Layer-22 is a sharp boundary** in Qwen2.5-7B: cheap content-blind selectors work for layers 23-27, full Q·K-derived selection needed for 0-22.
- Boundary is **architectural** (same in non-1M variant) but **model-dependent** (Qwen-3B has gradual degradation, smaller safe zone).
- Multi-needle exposes a selection-quality cost: training-free retrofit visibly underperforms dense on harder retrieval. Eval itself is brittle at long context — formatting failures even on dense baseline.

Status: clean publishable workshop-paper draft at `papers/05-late-layer-sparse.md`. 9 numbered results, discussion, open questions.

Open questions (not blockers):
1. Other model families (Llama, Mistral, etc.) — would need different architectures.
2. RULER multi-hop, MRCR — sturdier benchmarks than the brittle multi-needle eval.
3. Trained selector at the boundary layer (~1M params, would cross the "training-free" line but still cheap).
4. 128k+ end-to-end (needs quantization to fit Qwen-7B activations on the L40S 46GB).

### Track 2 — MemoryTier (`code/memory/`)

A drop-in agent memory tier. Stdlib only (SQLite + FTS5).

- **16 tools** for agent integration: log/search, structured facts, hierarchical summaries, sessions, importance, prompt-budget builder.
- **25 unit tests**, all passing.
- **Schema migration is idempotent** — existing v0/v1 DBs auto-upgrade.
- CLI inspector: `python -m memory.inspect <db>`.
- Real-LLM demo with Qwen2.5-7B-Instruct: `code/memory/examples/qwen_agent_demo.py`. Verified end-to-end tool calls.
- Integration guide: `code/memory/INTEGRATION.md` (when to call which tool, anti-patterns, RAG migration, auto-summarize via callback).

Status: ready to drop into your harness. Copy `code/memory/` over and `from memory import MemoryTier, tool_specs, dispatch_tool`.

## What I deliberately did NOT do

- Add semantic embeddings (v2 of memory tier) — heavier deps, you might prefer to wire your own.
- Pursue further sparse-attn optimization — diminishing returns; current 2.04× at 96k is the clean result.
- Restart any falsified directions (Bamba-base, training-free cheap selection on 1.5B at 32k, etc.).

## Cron / autonomous mode

Active: every 17 minutes (`7,24,41,58 * * * *`). Halt:

```
touch /home/kelvin/coding/ai/frontier/state/STOP
```

Resume by removing the STOP file, or just talk to me. Slow the cron back down with a simple "slow the cron" message any time.

## When you have 5 minutes

Read in this order:
1. `papers/05-late-layer-sparse.md` — Abstract + Result 6 (e2e speedup) is the headline.
2. `code/memory/README.md` + `INTEGRATION.md` — if you want to wire up the memory tier.
3. `state/LOG.md` (TL;DR at top) — full cycle history if you want.

Get well.
