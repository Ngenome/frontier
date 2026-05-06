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
  meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_log_ts ON log(ts);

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
        self.conn.commit()

    # ---- Episodic log ----

    def append(self, role: str, content: str, meta: dict | None = None) -> int:
        '''Append a turn to the log. Returns new row id.'''
        ts = time.time()
        meta_json = json.dumps(meta) if meta else None
        cur = self.conn.execute(
            'INSERT INTO log (ts, role, content, meta) VALUES (?, ?, ?, ?)',
            (ts, role, content, meta_json),
        )
        self.conn.commit()
        return cur.lastrowid

    def read_recent(self, n: int = 10) -> list[dict]:
        '''Return the last n log entries (oldest first).'''
        cur = self.conn.execute(
            'SELECT id, ts, role, content, meta FROM log ORDER BY id DESC LIMIT ?', (n,)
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

    # ---- Stats ----

    def stats(self) -> dict:
        return {
            'log_count': self.conn.execute('SELECT COUNT(*) FROM log').fetchone()[0],
            'facts_count': self.conn.execute('SELECT COUNT(*) FROM facts').fetchone()[0],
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
