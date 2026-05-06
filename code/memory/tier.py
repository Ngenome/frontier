'''Core MemoryTier implementation.'''
import json, sqlite3, time
from pathlib import Path
from typing import Any


SCHEMA = '''
CREATE TABLE IF NOT EXISTS log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  meta TEXT,
  importance INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_log_ts ON log(ts);
CREATE INDEX IF NOT EXISTS idx_log_importance ON log(importance);

CREATE VIRTUAL TABLE IF NOT EXISTS log_fts USING fts5(
  content, role,
  content='log', content_rowid='id',
  tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS log_ai AFTER INSERT ON log BEGIN
  INSERT INTO log_fts(rowid, content, role) VALUES (new.id, new.content, new.role);
END;
CREATE TRIGGER IF NOT EXISTS log_ad AFTER DELETE ON log BEGIN
  INSERT INTO log_fts(log_fts, rowid, content, role) VALUES ('delete', old.id, old.content, old.role);
END;
CREATE TRIGGER IF NOT EXISTS log_au AFTER UPDATE ON log BEGIN
  INSERT INTO log_fts(log_fts, rowid, content, role) VALUES ('delete', old.id, old.content, old.role);
  INSERT INTO log_fts(rowid, content, role) VALUES (new.id, new.content, new.role);
END;

CREATE TABLE IF NOT EXISTS facts (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  ts REAL NOT NULL,
  source TEXT
);

CREATE TABLE IF NOT EXISTS summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  level INTEGER NOT NULL,
  start_log_id INTEGER NOT NULL,
  end_log_id INTEGER NOT NULL,
  content TEXT NOT NULL,
  ts REAL NOT NULL,
  meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_summ_level ON summaries(level);
CREATE INDEX IF NOT EXISTS idx_summ_ts ON summaries(ts);
CREATE INDEX IF NOT EXISTS idx_summ_range ON summaries(start_log_id, end_log_id);

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
  content,
  content='summaries', content_rowid='id',
  tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS summ_ai AFTER INSERT ON summaries BEGIN
  INSERT INTO summaries_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS summ_ad AFTER DELETE ON summaries BEGIN
  INSERT INTO summaries_fts(summaries_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS summ_au AFTER UPDATE ON summaries BEGIN
  INSERT INTO summaries_fts(summaries_fts, rowid, content) VALUES ('delete', old.id, old.content);
  INSERT INTO summaries_fts(rowid, content) VALUES (new.id, new.content);
END;
'''


class MemoryTier:
    '''Structured agentic memory backed by SQLite.

    Methods are intended for direct use OR via the tool dispatcher in tools.py.
    '''

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # Idempotent migration for older DBs that lack importance column
        cols = {r['name'] for r in self.conn.execute('PRAGMA table_info(log)').fetchall()}
        if 'importance' not in cols:
            self.conn.execute('ALTER TABLE log ADD COLUMN importance INTEGER DEFAULT 0')
            self.conn.execute('CREATE INDEX IF NOT EXISTS idx_log_importance ON log(importance)')
        self.conn.commit()

    # ---- Episodic log ----

    def append(self, role: str, content: str, meta: dict | None = None, importance: int = 0) -> int:
        '''Append a turn to the log. Returns new row id.

        importance: integer flag. 0 = normal, 1 = noteworthy, 2 = key decision/commitment, etc.
        Higher values are surfaced first by `read_important` and bias `search_log` ranking.
        '''
        ts = time.time()
        meta_json = json.dumps(meta) if meta else None
        cur = self.conn.execute(
            'INSERT INTO log (ts, role, content, meta, importance) VALUES (?, ?, ?, ?, ?)',
            (ts, role, content, meta_json, importance),
        )
        self.conn.commit()
        return cur.lastrowid

    def mark_important(self, log_id: int, importance: int = 1) -> bool:
        '''Update an existing log entry's importance score. Returns True if found.'''
        cur = self.conn.execute('UPDATE log SET importance = ? WHERE id = ?', (importance, log_id))
        self.conn.commit()
        return cur.rowcount > 0

    def read_important(self, min_importance: int = 1, limit: int = 20) -> list[dict]:
        '''Return log entries at or above a given importance, newest first.'''
        rows = [dict(r) for r in self.conn.execute(
            'SELECT id, ts, role, content, meta, importance FROM log '
            'WHERE importance >= ? ORDER BY importance DESC, ts DESC LIMIT ?',
            (min_importance, limit),
        ).fetchall()]
        return [self._unmeta(r) for r in rows]

    def read_recent(self, n: int = 10) -> list[dict]:
        '''Return the last n log entries (oldest first).'''
        cur = self.conn.execute(
            'SELECT id, ts, role, content, meta, importance FROM log ORDER BY id DESC LIMIT ?', (n,)
        )
        rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()
        return [self._unmeta(r) for r in rows]

    def list_log(self, since_ts: float | None = None, until_ts: float | None = None, limit: int = 100) -> list[dict]:
        '''Return log entries within a time range.'''
        q = 'SELECT id, ts, role, content, meta FROM log WHERE 1=1'
        args = []
        if since_ts is not None:
            q += ' AND ts >= ?'; args.append(since_ts)
        if until_ts is not None:
            q += ' AND ts <= ?'; args.append(until_ts)
        q += ' ORDER BY ts ASC LIMIT ?'; args.append(limit)
        rows = [dict(r) for r in self.conn.execute(q, args).fetchall()]
        return [self._unmeta(r) for r in rows]

    def search_log(self, query: str, limit: int = 20) -> list[dict]:
        '''Keyword search over log content via FTS5. Returns matches with rank.'''
        cur = self.conn.execute(
            '''SELECT log.id, log.ts, log.role, log.content, log.meta, log_fts.rank
               FROM log_fts JOIN log ON log.id = log_fts.rowid
               WHERE log_fts MATCH ?
               ORDER BY log_fts.rank
               LIMIT ?''',
            (query, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return [self._unmeta(r) for r in rows]

    def whats_new(self, since_ts: float, limit: int = 100) -> list[dict]:
        '''Convenience: log entries since a timestamp.'''
        return self.list_log(since_ts=since_ts, limit=limit)

    # ---- Sessions (auto-detected from time gaps) ----

    def detect_sessions(self, gap_seconds: float = 7200.0) -> list[dict]:
        '''Return session ranges by detecting time gaps in the log.

        Two consecutive log entries with `ts` more than `gap_seconds` apart start a new session.
        Returns a list of dicts with start_log_id, end_log_id, start_ts, end_ts, n_entries.
        Computed on the fly — no persistence — so safe to call any time.
        '''
        cur = self.conn.execute('SELECT id, ts FROM log ORDER BY id ASC')
        rows = cur.fetchall()
        if not rows:
            return []
        sessions = []
        cur_start_id = rows[0]['id']
        cur_start_ts = rows[0]['ts']
        prev_id = cur_start_id
        prev_ts = cur_start_ts
        n = 1
        for r in rows[1:]:
            if r['ts'] - prev_ts > gap_seconds:
                sessions.append({'start_log_id': cur_start_id, 'end_log_id': prev_id, 'start_ts': cur_start_ts, 'end_ts': prev_ts, 'n_entries': n})
                cur_start_id = r['id']
                cur_start_ts = r['ts']
                n = 1
            else:
                n += 1
            prev_id = r['id']
            prev_ts = r['ts']
        sessions.append({'start_log_id': cur_start_id, 'end_log_id': prev_id, 'start_ts': cur_start_ts, 'end_ts': prev_ts, 'n_entries': n})
        # Number them oldest-first as session_idx
        for i, s in enumerate(sessions):
            s['session_idx'] = i
        return sessions

    def session_log(self, session_idx: int, gap_seconds: float = 7200.0) -> dict:
        '''Return log entries for a specific session (by index in detect_sessions output).'''
        sessions = self.detect_sessions(gap_seconds)
        if session_idx < 0:
            session_idx = len(sessions) + session_idx
        if not (0 <= session_idx < len(sessions)):
            return {'error': f'session_idx {session_idx} out of range (have {len(sessions)} sessions)'}
        s = sessions[session_idx]
        rows = [dict(r) for r in self.conn.execute(
            'SELECT id, ts, role, content, meta FROM log WHERE id BETWEEN ? AND ? ORDER BY id ASC',
            (s['start_log_id'], s['end_log_id']),
        ).fetchall()]
        s['log_entries'] = [self._unmeta(r) for r in rows]
        return s

    # ---- Structured facts ----

    def remember(self, key: str, value: Any, source: str | None = None) -> None:
        '''Store/overwrite a structured fact.'''
        self.conn.execute(
            'INSERT INTO facts (key, value, ts, source) VALUES (?, ?, ?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value=excluded.value, ts=excluded.ts, source=excluded.source',
            (key, json.dumps(value), time.time(), source),
        )
        self.conn.commit()

    def lookup(self, key: str) -> Any:
        '''Retrieve a structured fact. Returns None if missing.'''
        cur = self.conn.execute('SELECT value, ts, source FROM facts WHERE key = ?', (key,))
        row = cur.fetchone()
        if row is None:
            return None
        return {'key': key, 'value': json.loads(row['value']), 'ts': row['ts'], 'source': row['source']}

    def forget(self, key: str) -> bool:
        '''Delete a fact. Returns True if existed, False otherwise.'''
        cur = self.conn.execute('DELETE FROM facts WHERE key = ?', (key,))
        self.conn.commit()
        return cur.rowcount > 0

    def list_facts(self) -> list[dict]:
        '''Return all facts.'''
        rows = [dict(r) for r in self.conn.execute('SELECT key, value, ts, source FROM facts ORDER BY ts DESC').fetchall()]
        for r in rows:
            r['value'] = json.loads(r['value'])
        return rows

    # ---- Hierarchical summaries (agent-driven) ----

    def summarize_section(self, start_log_id: int, end_log_id: int, content: str, level: int = 1, meta: dict | None = None) -> int:
        '''Store a summary covering log entries [start_log_id, end_log_id] at a given abstraction level.

        The agent provides the summary text via its own LLM. Level 1 summaries cover raw log entries;
        level 2 summaries cover larger spans (typically grouping level-1 summaries' ranges); etc.
        Returns the new summary id.
        '''
        if start_log_id > end_log_id:
            raise ValueError(f'start_log_id ({start_log_id}) > end_log_id ({end_log_id})')
        if level < 1:
            raise ValueError(f'level must be >= 1, got {level}')
        meta_json = json.dumps(meta) if meta else None
        cur = self.conn.execute(
            'INSERT INTO summaries (level, start_log_id, end_log_id, content, ts, meta) VALUES (?, ?, ?, ?, ?, ?)',
            (level, start_log_id, end_log_id, content, time.time(), meta_json),
        )
        self.conn.commit()
        return cur.lastrowid

    def list_summaries(self, level: int | None = None, since_ts: float | None = None, until_ts: float | None = None, limit: int = 50) -> list[dict]:
        '''List summaries, optionally filtered by level and/or creation time.'''
        q = 'SELECT id, level, start_log_id, end_log_id, content, ts, meta FROM summaries WHERE 1=1'
        args = []
        if level is not None:
            q += ' AND level = ?'; args.append(level)
        if since_ts is not None:
            q += ' AND ts >= ?'; args.append(since_ts)
        if until_ts is not None:
            q += ' AND ts <= ?'; args.append(until_ts)
        q += ' ORDER BY start_log_id ASC LIMIT ?'; args.append(limit)
        rows = [dict(r) for r in self.conn.execute(q, args).fetchall()]
        return [self._unmeta(r) for r in rows]

    def search_summaries(self, query: str, limit: int = 20) -> list[dict]:
        '''FTS5 keyword search over summary content.'''
        cur = self.conn.execute(
            '''SELECT s.id, s.level, s.start_log_id, s.end_log_id, s.content, s.ts, s.meta, summaries_fts.rank
               FROM summaries_fts JOIN summaries s ON s.id = summaries_fts.rowid
               WHERE summaries_fts MATCH ?
               ORDER BY summaries_fts.rank
               LIMIT ?''',
            (query, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return [self._unmeta(r) for r in rows]

    def expand_summary(self, summary_id: int) -> dict:
        '''Return the summary plus all log entries it covers.'''
        cur = self.conn.execute(
            'SELECT id, level, start_log_id, end_log_id, content, ts, meta FROM summaries WHERE id = ?',
            (summary_id,),
        )
        row = cur.fetchone()
        if row is None:
            return {'error': f'summary {summary_id} not found'}
        s = self._unmeta(dict(row))
        log_rows = [dict(r) for r in self.conn.execute(
            'SELECT id, ts, role, content, meta FROM log WHERE id BETWEEN ? AND ? ORDER BY id ASC',
            (s['start_log_id'], s['end_log_id']),
        ).fetchall()]
        s['log_entries'] = [self._unmeta(r) for r in log_rows]
        return s

    def summary_tree(self) -> list[dict]:
        '''Hierarchical view: summaries grouped by level (highest first), with overlap info.

        Higher levels go first (most abstract). Useful for an agent doing top-down recall.
        '''
        rows = [dict(r) for r in self.conn.execute(
            'SELECT id, level, start_log_id, end_log_id, content, ts FROM summaries '
            'ORDER BY level DESC, start_log_id ASC'
        ).fetchall()]
        return rows

    def delete_summary(self, summary_id: int) -> bool:
        '''Remove a summary by id.'''
        cur = self.conn.execute('DELETE FROM summaries WHERE id = ?', (summary_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def summarize_pending(self, summarizer, min_pending: int = 10, level: int = 1, max_entries: int = 100) -> dict | None:
        '''Auto-summarize unsummarized log entries via a user-supplied callback.

        `summarizer` is a callable: list[dict] -> str. The harness provides this so MemoryTier
        stays LLM-agnostic. Returns {summary_id, covered} on success, None if nothing to do.

        Usage:
            def my_summarizer(entries):
                prompt = "Summarize this conversation:\\n" + "\\n".join(f"[{e['role']}] {e['content']}" for e in entries)
                return my_llm.generate(prompt)

            result = mem.summarize_pending(my_summarizer, min_pending=20)
        '''
        pending = self.unsummarized_log(level=level)
        if len(pending) < min_pending:
            return None
        take = pending[:max_entries]
        summary_text = summarizer(take)
        if not isinstance(summary_text, str) or not summary_text.strip():
            return None
        sid = self.summarize_section(take[0]['id'], take[-1]['id'], summary_text, level=level)
        return {'summary_id': sid, 'covered': len(take), 'first_id': take[0]['id'], 'last_id': take[-1]['id']}

    def unsummarized_log(self, level: int = 1) -> list[dict]:
        '''Return log entries NOT covered by any summary at the given level.

        Useful for an agent to know what new content needs summarizing. Defaults to level 1.
        '''
        rows = [dict(r) for r in self.conn.execute('''
            SELECT id, ts, role, content, meta FROM log
            WHERE id NOT IN (
              SELECT log.id FROM log JOIN summaries s
              ON s.level = ? AND log.id BETWEEN s.start_log_id AND s.end_log_id
            )
            ORDER BY id ASC
        ''', (level,)).fetchall()]
        return [self._unmeta(r) for r in rows]

    # ---- Context window builder ----

    def build_context_window(self, char_budget: int = 4000, recent_min: int = 5,
                             top_summary_levels: int = 2, important_min: int = 1,
                             tokenizer=None) -> dict:
        '''Return a memory snapshot fitting within `char_budget` (or token budget if `tokenizer` given).

        Layout strategy (greedy, in priority order):
          1. All structured facts (usually small).
          2. Top-level summaries (most abstract first, up to top_summary_levels distinct levels).
          3. Important entries (>= important_min) — ensures key decisions surface.
          4. Recent log entries — at least `recent_min` even if budget is tight.

        Returns a dict: {facts, summaries, important, recent, used_chars/used_tokens}.
        Each section is clipped or omitted to fit the budget.
        '''
        used = 0
        out = {'facts': [], 'summaries': [], 'important': [], 'recent': []}

        def measure(text: str) -> int:
            if tokenizer is None:
                return len(text)
            return len(tokenizer.encode(text)) if hasattr(tokenizer, 'encode') else len(tokenizer(text))

        # 1. Facts
        for f in self.list_facts():
            line = f"{f['key']}: {f['value']}"
            cost = measure(line)
            if used + cost > char_budget:
                break
            out['facts'].append(f)
            used += cost

        # 2. Top-level summaries
        sums = self.summary_tree()
        if sums:
            max_level = sums[0]['level']
            min_kept = max(1, max_level - top_summary_levels + 1)
            for s in sums:
                if s['level'] < min_kept:
                    break
                cost = measure(s['content'])
                if used + cost > char_budget:
                    break
                out['summaries'].append(s)
                used += cost

        # 3. Important entries (skip ones already covered by recent below — handled later)
        important_entries = self.read_important(min_importance=important_min, limit=20)
        important_ids = set()
        for r in important_entries:
            cost = measure(f"[{r['role']}] {r['content']}")
            if used + cost > char_budget:
                break
            out['important'].append(r)
            important_ids.add(r['id'])
            used += cost

        # 4. Recent log — guaranteed minimum, then more as budget allows
        recent = self.read_recent(50)
        # First pass: always include recent_min entries (oldest of those still recent)
        guaranteed = recent[-recent_min:] if recent_min > 0 else []
        guaranteed_ids = {r['id'] for r in guaranteed}
        # Drop important entries already loaded if also in recent_min — avoid duplication
        for r in guaranteed:
            if r['id'] in important_ids:
                continue
            cost = measure(f"[{r['role']}] {r['content']}")
            out['recent'].append(r)
            used += cost  # NOTE: guaranteed even if it pushes over budget
        # Second pass: fill remaining budget with older recent entries (not yet included)
        older = recent[:-recent_min] if recent_min > 0 else recent
        for r in reversed(older):
            if r['id'] in important_ids or r['id'] in guaranteed_ids:
                continue
            cost = measure(f"[{r['role']}] {r['content']}")
            if used + cost > char_budget:
                break
            out['recent'].insert(0, r)  # keep chronological order
            used += cost

        out['used_chars' if tokenizer is None else 'used_tokens'] = used
        out['budget'] = char_budget
        return out

    # ---- Stats ----

    def stats(self) -> dict:
        return {
            'log_count': self.conn.execute('SELECT COUNT(*) FROM log').fetchone()[0],
            'facts_count': self.conn.execute('SELECT COUNT(*) FROM facts').fetchone()[0],
            'summaries_count': self.conn.execute('SELECT COUNT(*) FROM summaries').fetchone()[0],
            'db_size_bytes': self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def close(self):
        self.conn.close()

    @staticmethod
    def _unmeta(row: dict) -> dict:
        if row.get('meta'):
            try:
                row['meta'] = json.loads(row['meta'])
            except Exception:
                pass
        return row
