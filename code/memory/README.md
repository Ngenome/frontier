# MemoryTier — structured agentic memory

A small, dependency-free (stdlib + sqlite) memory layer for LLM agent harnesses. Replaces naive RAG with three explicit tiers your agent can navigate via tools.

## Why

Naive RAG (chunk → embed → top-k similarity) loses structure. Agents need:
- **Recent** turns (always loaded into context)
- **Episodic log** (queryable history with keyword + time)
- **Structured facts** (explicit key-value the agent writes/reads deliberately)

This package provides those three tiers and a clean tool surface so your model can navigate them.

## Install

```python
# Just copy code/memory/ into your agent harness. No pip deps.
from memory import MemoryTier, tool_specs, dispatch_tool
```

Requires Python 3.10+ and SQLite (built into stdlib).

## Quick start

```python
from memory import MemoryTier, dispatch_tool, tool_specs

mem = MemoryTier("agent.db")

# As the agent runs, append turns to the log
mem.append("user", "Hi, my name is Kelvin")
mem.append("assistant", "Nice to meet you, Kelvin")

# Store explicit facts the agent learns
mem.remember("user_name", "Kelvin", source="introduction")

# Recall later (in this or future sessions, same .db file)
mem.lookup("user_name")
# => {'key': 'user_name', 'value': 'Kelvin', 'ts': 1778..., 'source': 'introduction'}

# Search the log
mem.search_log("name")
# => [matching log entries with FTS5 ranking]

# Last N turns
mem.read_recent(5)
```

## Agent integration (tool calls)

```python
# Register tools with your agent's LLM
specs = tool_specs()  # OpenAI/Anthropic-compatible spec list

# When the model calls a tool:
result = dispatch_tool(mem, tool_name, tool_args)
# => {'ok': True, 'result': ...} or {'ok': False, 'error': ...}
```

Tools registered (12):

Episodic log (v0):
- `read_recent(n)` — last N turns
- `search_log(query, limit)` — FTS5 keyword search across log
- `whats_new(since_ts, limit)` — entries since a timestamp

Structured facts (v0):
- `remember(key, value, source?)` — store fact
- `lookup(key)` — retrieve fact
- `forget(key)` — delete fact
- `list_facts()` — all facts

Hierarchical summaries (v1):
- `summarize_section(start_log_id, end_log_id, content, level=1)` — agent stores its own summary
- `list_summaries(level?, since_ts?, until_ts?, limit)` — listed by start position
- `search_summaries(query, limit)` — FTS5 over summaries
- `expand_summary(summary_id)` — drill down: returns the summary + all log entries it covers
- `unsummarized_log(level=1)` — log entries not yet covered, so the agent knows what to summarize next

Sessions (v1.1, auto-detected from time gaps):
- `detect_sessions(gap_seconds=7200)` — list session ranges (oldest first)
- `session_log(session_idx, gap_seconds=7200)` — full entries from one session (negative idx allowed: -1 = newest)

Importance scoring (v1.2):
- `append(role, content, meta, importance=0)` — set at write time
- `mark_important(log_id, importance=1)` — bump after the fact
- `read_important(min_importance=1, limit)` — surface key decisions/commitments

## Design choices

- **SQLite** for everything. Single file. Survives restarts. No daemon, no setup.
- **FTS5** for keyword search — full-text indexing built into SQLite. Phrase queries, AND/OR/NOT.
- **JSON-encoded fact values** — flexible schemas without ORM overhead.
- **Tool dispatch returns `{ok, result}` or `{ok, error}`** — robust against agent loops that mishandle exceptions.
- **No embeddings or LLM dependencies in v0**. Adds quickly when you want them; doesn't block usage if you don't.

## Roadmap

✅ **v0** — episodic log + facts + FTS5 search + tool API (cycle 25)

✅ **v1** — agent-driven hierarchical summaries with drill-down via `expand_summary` (cycle 26)

v2: optional sentence-embedding index over log content (sentence-transformers + sqlite-vss or faiss). Use only when keyword search misses semantic matches.

v3: importance scoring — the agent flags high-priority log entries; recall prefers them. Avoids "drowning in low-value chatter."

v4: time-bucketed automatic session detection — group log entries into sessions by time gaps, expose as a session-level abstraction even before the agent has summarized them.

## Smoke test

```bash
python -m memory.test_memory
```

Creates a temp DB, appends a fake conversation, exercises all tools, prints results.

## CLI inspector

Inspect a memory DB after your harness has run:

```bash
python -m memory.inspect agent.db                  # overview (recent log + facts + summaries + stats)
python -m memory.inspect agent.db log --n 50       # last 50 log entries
python -m memory.inspect agent.db facts            # all structured facts
python -m memory.inspect agent.db summaries        # all summaries (highest level first)
python -m memory.inspect agent.db search "topic"   # FTS5 search across log + summaries
python -m memory.inspect agent.db stats            # counts + DB size
```

Useful for debugging: see what your agent remembered, what it summarized, what facts it stored.

## Integration

See [INTEGRATION.md](INTEGRATION.md) for the agent-loop pattern, system-prompt templates, and migration notes from naive RAG.

See [examples/agent_loop.py](examples/agent_loop.py) for a minimal end-to-end loop (provider-agnostic; replace the stub `call_llm` with your model).
