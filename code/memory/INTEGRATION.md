# Integration guide — MemoryTier in an agent harness

This guide shows the *pattern* of using MemoryTier in a real agent loop. The pattern is provider-agnostic — works with any LLM that supports tool calls.

## The core pattern

Each turn of an agent loop:

1. **Build the prompt** from a small "always-loaded" prefix of memory:
   - Pinned facts (`list_facts()`)
   - Top-level summaries (`list_summaries(level=max)`)
   - Recent turns (`read_recent(n=20)`)
2. **Add the user's new input.**
3. **Run the LLM** with the memory tools registered.
4. **Execute any tool calls** the model makes (search, lookup, expand_summary, etc).
5. **Append the model's final answer** to the log.
6. **Periodically summarize** when the unsummarized log gets too long.

## Why this beats naive RAG

| Concern | Naive RAG | MemoryTier |
|---|---|---|
| Retrieval | Top-k similarity over chunks | Agent-driven via tools |
| Loses structure? | Yes (chunks have no temporal/causal links) | No (log preserves order, summaries preserve hierarchy) |
| Reliability | Misses when wording differs from query | FTS + agent reasoning + structured facts |
| Multi-step retrieval | Single query, single shot | Agent can drill down: summary → expand → log |
| Persistent facts | Store in vector DB (search-only) | First-class structured facts with explicit lookup |
| Debuggability | "Why didn't it find it?" | Inspect log, summaries, facts directly via CLI |

## When to call which tool

| Situation | Tool |
|---|---|
| Need user's name, project, preferences | `lookup(key)` |
| User refers to "what we discussed earlier" | `search_log(query)` then maybe `expand_summary` |
| Agent is about to make an important commitment | `remember(key, value)` after the decision |
| Recovering from a crash / new session | `read_recent(20)` + `list_summaries(level=2)` for context recovery |
| Log getting long (>200 turns) | Agent self-prompts `unsummarized_log()` then `summarize_section()` |
| User asks "what's new since X" | `whats_new(since_ts=X)` |

## Suggested system prompt fragment

```
You have access to a persistent memory tier. Use these tools deliberately:

- Before answering questions about the user, their preferences, or past decisions,
  use `lookup` (for known fact keys) or `search_log` (for free-form recall).
- When the user states a preference or commitment, use `remember(key, value)` so
  it persists across sessions.
- When the conversation has reached ~30 turns since the last summary, use
  `unsummarized_log()` to see what's pending and `summarize_section()` to roll it up.
- Don't dump all of memory into the prompt — query it deliberately.
```

## Threshold knobs

These are rules of thumb — tune for your model's context size and your conversation style.

| Knob | Default | When to change |
|---|---|---|
| recent_turns_in_prompt | 10–20 | Smaller context model: 5; very long context: 50 |
| summarize_when_unsummarized > | 30 turns | More chatty agents → smaller threshold |
| level-2 summary every | 4× level-1 summaries | Deep history sessions: 8× |
| fact-write trigger | After model says "I'll remember that..." or sees an explicit user preference | — |

## Building the prompt prefix within a token/char budget

```python
ctx = mem.build_context_window(char_budget=4000, recent_min=5)
# ctx = {'facts': [...], 'summaries': [...], 'important': [...], 'recent': [...], 'used_chars': N, 'budget': 4000}
```

Strategy is greedy in priority order: facts → top-level summaries → important entries → recent log. `recent_min` guarantees at least N recent turns even if it pushes slightly over budget. Pass a `tokenizer` callable/object (with `.encode()`) for token-accurate counts.

Compose into your prompt:

```python
def render_prefix(ctx):
    parts = []
    if ctx['facts']:
        parts.append('Known facts:\n' + '\n'.join(f"- {f['key']}: {f['value']}" for f in ctx['facts']))
    if ctx['summaries']:
        parts.append('Earlier context:\n' + '\n'.join(f"- (L{s['level']}) {s['content']}" for s in ctx['summaries']))
    if ctx['important']:
        parts.append('Key decisions:\n' + '\n'.join(f"- [{r['role']}] {r['content']}" for r in ctx['important']))
    return '\n\n'.join(parts), [{'role': r['role'], 'content': r['content']} for r in ctx['recent']]
```

## Auto-summarization (LLM-agnostic)

Memory tier doesn't ship its own LLM. To auto-summarize on a schedule, supply a callback:

```python
def my_summarizer(entries: list[dict]) -> str:
    convo = "\n".join(f"[{e['role']}] {e['content']}" for e in entries)
    return my_llm.generate(
        f"Summarize this conversation in one paragraph:\n\n{convo}"
    )

# Between turns or on a timer:
result = mem.summarize_pending(my_summarizer, min_pending=20)
if result:
    print(f"summarized {result['covered']} entries → summary #{result['summary_id']}")
```

The callback gets the unsummarized log entries; it returns the summary text. MemoryTier handles the rest (storage, indexing, range tracking via `unsummarized_log`).

## Common pitfalls

1. **Dumping the whole log into the prompt.** Don't. That defeats the whole point. Just include `read_recent(N)` and let the agent search/expand on demand.
2. **Auto-summarizing every turn.** Wastes LLM calls. Summarize when there's a meaningful chunk (≥10 turns).
3. **Forgetting to log assistant responses.** Both `user` and `assistant` turns must be `append()`-ed; otherwise the log is incomplete and `whats_new` returns wrong data.
4. **Using FTS when you need exact lookups.** If the agent stores `user_name` as a fact, retrieve it with `lookup("user_name")`, not `search_log("user name")`.

## Migration from naive RAG

If you currently do `embed → vector DB → top-k → stuff into prompt`:

1. Keep the vector DB if you want — MemoryTier doesn't replace document retrieval.
2. Add MemoryTier as a *complementary* layer for **conversational state** (chat history, decisions, preferences).
3. Treat the vector DB as "external knowledge" and MemoryTier as "what we said and decided."
4. The two compose: agent uses MemoryTier to decide *when* to query the vector DB, and stores the relevant retrieved chunks back into facts/summaries for future reuse.

## See also

- `examples/agent_loop.py` — minimal end-to-end loop pattern (provider-agnostic)
- `README.md` — API reference
- `inspect.py` — CLI for debugging your agent's memory after a session
