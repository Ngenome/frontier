'''
MemoryTier v0 — structured agentic memory.

Designed to replace naive RAG for agent harnesses. Three tiers:
  - Recent: last N turns (always loaded into context)
  - Episodic: chronological log, queryable by time/keyword
  - Facts: structured key-value store for explicit knowledge

Agent calls memory via tools:
  read_recent(n)           — recent conversation
  list_log(time_range)     — episodic log entries
  search_log(query)        — keyword search across log (SQLite FTS5)
  remember(key, value)     — store a structured fact
  lookup(key)              — retrieve a structured fact
  forget(key)              — delete a fact
  whats_new(since)         — log entries since a timestamp

Persistence: SQLite. Single .db file per agent session.
'''
from .tier import MemoryTier
from .tools import tool_specs, dispatch_tool

__all__ = ['MemoryTier', 'tool_specs', 'dispatch_tool']
