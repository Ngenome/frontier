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

Tools registered:
- `read_recent(n)` — last N turns
- `search_log(query, limit)` — FTS5 keyword search across log
- `whats_new(since_ts, limit)` — entries since a timestamp
- `remember(key, value, source?)` — store fact
- `lookup(key)` — retrieve fact
- `forget(key)` — delete fact
- `list_facts()` — all facts

## Design choices

- **SQLite** for everything. Single file. Survives restarts. No daemon, no setup.
- **FTS5** for keyword search — full-text indexing built into SQLite. Phrase queries, AND/OR/NOT.
- **JSON-encoded fact values** — flexible schemas without ORM overhead.
- **Tool dispatch returns `{ok, result}` or `{ok, error}`** — robust against agent loops that mishandle exceptions.
- **No embeddings or LLM dependencies in v0**. Adds quickly when you want them; doesn't block usage if you don't.

## Roadmap

v1 (next): hierarchical summaries (per-session, per-day) generated on-demand by the agent's own LLM. Stores summary text in a separate table so `summarize_history(time_range)` is one SQL lookup, not a re-summarization.

v2: optional sentence-embedding index over log content (sentence-transformers + sqlite-vss or faiss). Use only when keyword search misses semantic matches.

v3: importance scoring — the agent flags high-priority log entries; recall prefers them. Avoids "drowning in low-value chatter."

## Smoke test

```bash
python -m memory.test_memory
```

Creates a temp DB, appends a fake conversation, exercises all tools, prints results.
