'''CLI inspector for a MemoryTier SQLite DB.

Usage:
  python -m memory.inspect <db_path>                         # overview
  python -m memory.inspect <db_path> log [--n N]             # recent log entries
  python -m memory.inspect <db_path> facts                   # all structured facts
  python -m memory.inspect <db_path> summaries [--level L]   # summaries (highest level first)
  python -m memory.inspect <db_path> search <query>          # FTS5 search across log+summaries
  python -m memory.inspect <db_path> stats                   # counts + DB size
  python -m memory.inspect <db_path> sessions [--gap-seconds] # auto-detected sessions by time gap
'''
import argparse
import datetime as _dt
import sys
import textwrap
from pathlib import Path
from .tier import MemoryTier


def _ts(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')


def _wrap(text: str, indent: int = 4, width: int = 96) -> str:
    if not text:
        return ''
    pad = ' ' * indent
    return textwrap.fill(text, width=width, initial_indent=pad, subsequent_indent=pad)


def cmd_overview(m: MemoryTier):
    s = m.stats()
    sessions = m.detect_sessions()
    print(f"DB: {m.db_path}  ({s['db_size_bytes']/1024:.1f} KB)")
    print(f"  log entries:    {s['log_count']}")
    print(f"  facts:          {s['facts_count']}")
    print(f"  summaries:      {s['summaries_count']}")
    print(f"  sessions:       {len(sessions)} (auto-detected, 2h gap)")
    print()
    if s['log_count'] == 0 and s['facts_count'] == 0:
        print('(empty memory)')
        return

    if s['summaries_count'] > 0:
        print('--- summaries (top-level first) ---')
        for sm in sorted(m.summary_tree(), key=lambda x: (-x['level'], x['start_log_id']))[:10]:
            print(f"  L{sm['level']} #{sm['id']} log[{sm['start_log_id']}..{sm['end_log_id']}]  {_ts(sm['ts'])}")
            print(_wrap(sm['content']))
        print()

    if s['log_count'] > 0:
        print('--- recent log (last 5) ---')
        for r in m.read_recent(5):
            print(f"  #{r['id']} {_ts(r['ts'])} [{r['role']}]")
            print(_wrap(r['content']))
        print()

    if s['facts_count'] > 0:
        print('--- facts ---')
        for f in m.list_facts():
            src = f' (source={f["source"]})' if f.get('source') else ''
            print(f"  {f['key']}: {f['value']}{src}")


def cmd_log(m: MemoryTier, n: int):
    rows = m.read_recent(n)
    if not rows:
        print('(no log entries)')
        return
    for r in rows:
        print(f"#{r['id']} {_ts(r['ts'])} [{r['role']}]")
        print(_wrap(r['content']))
        print()


def cmd_facts(m: MemoryTier):
    rows = m.list_facts()
    if not rows:
        print('(no facts)')
        return
    for f in rows:
        src = f' (source={f["source"]})' if f.get('source') else ''
        print(f"{f['key']}: {f['value']}  [{_ts(f['ts'])}]{src}")


def cmd_summaries(m: MemoryTier, level: int | None):
    rows = m.list_summaries(level=level)
    if not rows:
        print('(no summaries)')
        return
    for s in rows:
        print(f"L{s['level']} #{s['id']}  log[{s['start_log_id']}..{s['end_log_id']}]  {_ts(s['ts'])}")
        print(_wrap(s['content']))
        print()


def cmd_search(m: MemoryTier, query: str):
    log_hits = m.search_log(query, limit=10)
    summ_hits = m.search_summaries(query, limit=10)
    if not log_hits and not summ_hits:
        print(f'no matches for {query!r}')
        return
    if log_hits:
        print(f'--- log matches ({len(log_hits)}) ---')
        for r in log_hits:
            print(f"  #{r['id']} {_ts(r['ts'])} [{r['role']}]  rank={r.get('rank', 0):.3f}")
            print(_wrap(r['content']))
            print()
    if summ_hits:
        print(f'--- summary matches ({len(summ_hits)}) ---')
        for s in summ_hits:
            print(f"  L{s['level']} #{s['id']} log[{s['start_log_id']}..{s['end_log_id']}]  rank={s.get('rank', 0):.3f}")
            print(_wrap(s['content']))
            print()


def cmd_stats(m: MemoryTier):
    s = m.stats()
    sessions = m.detect_sessions()
    print(f"db_size_kb:       {s['db_size_bytes']/1024:.1f}")
    print(f"log_count:        {s['log_count']}")
    print(f"facts_count:      {s['facts_count']}")
    print(f"summaries_count:  {s['summaries_count']}")
    print(f"sessions_count:   {len(sessions)}")


def cmd_sessions(m: MemoryTier, gap_seconds: float):
    sessions = m.detect_sessions(gap_seconds)
    if not sessions:
        print('(no sessions)')
        return
    for s in sessions:
        print(f"#{s['session_idx']}  {_ts(s['start_ts'])} → {_ts(s['end_ts'])}  log[{s['start_log_id']}..{s['end_log_id']}]  {s['n_entries']} entries")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='memory.inspect', description='Inspect a MemoryTier DB.')
    ap.add_argument('db', help='Path to SQLite DB')
    sub = ap.add_subparsers(dest='cmd')
    sub.add_parser('overview')
    p_log = sub.add_parser('log'); p_log.add_argument('--n', type=int, default=20)
    sub.add_parser('facts')
    p_summ = sub.add_parser('summaries'); p_summ.add_argument('--level', type=int, default=None)
    p_search = sub.add_parser('search'); p_search.add_argument('query')
    sub.add_parser('stats')
    p_sess = sub.add_parser('sessions'); p_sess.add_argument('--gap-seconds', type=float, default=7200.0)
    args = ap.parse_args(argv)

    db = Path(args.db)
    if not db.exists():
        print(f'no such file: {db}', file=sys.stderr)
        return 2

    m = MemoryTier(db)
    try:
        cmd = args.cmd or 'overview'
        if cmd == 'overview':
            cmd_overview(m)
        elif cmd == 'log':
            cmd_log(m, args.n)
        elif cmd == 'facts':
            cmd_facts(m)
        elif cmd == 'summaries':
            cmd_summaries(m, args.level)
        elif cmd == 'search':
            cmd_search(m, args.query)
        elif cmd == 'stats':
            cmd_stats(m)
        elif cmd == 'sessions':
            cmd_sessions(m, args.gap_seconds)
        else:
            ap.print_help()
            return 2
    finally:
        m.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
