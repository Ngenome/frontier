'''Unit tests for MemoryTier. Run with: python -m memory.test_unit'''
import json
import tempfile
import time
import unittest
from pathlib import Path

from .tier import MemoryTier
from .tools import dispatch_tool, tool_specs


class MemoryTierTests(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        f.close()
        self.db_path = f.name
        self.m = MemoryTier(self.db_path)

    def tearDown(self):
        self.m.close()
        Path(self.db_path).unlink(missing_ok=True)

    # -- log --
    def test_append_returns_id(self):
        a = self.m.append('user', 'hi')
        b = self.m.append('assistant', 'hello')
        self.assertEqual(a, 1)
        self.assertEqual(b, 2)

    def test_read_recent_oldest_first(self):
        for i in range(5):
            self.m.append('user', f'msg{i}')
        rows = self.m.read_recent(3)
        self.assertEqual([r['content'] for r in rows], ['msg2', 'msg3', 'msg4'])

    def test_search_log_fts(self):
        self.m.append('user', 'I love prosaic responses')
        self.m.append('user', 'I hate bullet points')
        rows = self.m.search_log('bullet')
        self.assertEqual(len(rows), 1)
        self.assertIn('bullet', rows[0]['content'])

    # -- facts --
    def test_remember_lookup_forget(self):
        self.m.remember('color', 'blue', source='preference')
        r = self.m.lookup('color')
        self.assertEqual(r['value'], 'blue')
        self.assertEqual(r['source'], 'preference')
        self.assertTrue(self.m.forget('color'))
        self.assertIsNone(self.m.lookup('color'))
        self.assertFalse(self.m.forget('color'))

    def test_remember_overwrites(self):
        self.m.remember('k', 'v1')
        self.m.remember('k', 'v2')
        self.assertEqual(self.m.lookup('k')['value'], 'v2')

    def test_facts_jsonable(self):
        val = {'nested': [1, 2, {'x': 'y'}]}
        self.m.remember('complex', val)
        self.assertEqual(self.m.lookup('complex')['value'], val)

    # -- summaries --
    def test_summarize_validates_range(self):
        self.m.append('user', 'a')
        self.m.append('user', 'b')
        with self.assertRaises(ValueError):
            self.m.summarize_section(2, 1, 'reversed range')
        with self.assertRaises(ValueError):
            self.m.summarize_section(1, 2, 'bad level', level=0)

    def test_expand_summary_returns_log_entries(self):
        ids = [self.m.append('user', f'turn{i}') for i in range(5)]
        sid = self.m.summarize_section(ids[1], ids[3], 'turns 2..4', level=1)
        e = self.m.expand_summary(sid)
        self.assertEqual(len(e['log_entries']), 3)
        self.assertEqual(e['log_entries'][0]['content'], 'turn1')

    def test_unsummarized_log(self):
        ids = [self.m.append('user', f'turn{i}') for i in range(5)]
        self.m.summarize_section(ids[0], ids[2], 'first three')
        un = self.m.unsummarized_log()
        contents = [r['content'] for r in un]
        self.assertEqual(contents, ['turn3', 'turn4'])

    def test_search_summaries_fts(self):
        self.m.append('user', 'a')
        self.m.summarize_section(1, 1, 'discussion of memory architectures')
        self.m.summarize_section(1, 1, 'follow-up on tokenizers')
        rows = self.m.search_summaries('memory')
        self.assertEqual(len(rows), 1)

    # -- sessions --
    def test_detect_sessions_splits_by_gap(self):
        # Insert with explicit ts
        for ts, text in [(1000.0, 'a'), (1001.0, 'b'), (10000.0, 'c'), (10001.0, 'd')]:
            self.m.conn.execute('INSERT INTO log (ts, role, content, meta) VALUES (?, ?, ?, ?)', (ts, 'user', text, None))
        self.m.conn.commit()
        sessions = self.m.detect_sessions(gap_seconds=7200)
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]['n_entries'], 2)
        self.assertEqual(sessions[1]['n_entries'], 2)

    def test_session_log_negative_idx(self):
        for ts, text in [(1000.0, 'a'), (10000.0, 'b')]:
            self.m.conn.execute('INSERT INTO log (ts, role, content, meta) VALUES (?, ?, ?, ?)', (ts, 'user', text, None))
        self.m.conn.commit()
        last = self.m.session_log(-1)
        self.assertEqual(last['log_entries'][0]['content'], 'b')
        first = self.m.session_log(0)
        self.assertEqual(first['log_entries'][0]['content'], 'a')

    # -- tools --
    def test_tool_specs_count(self):
        specs = tool_specs()
        self.assertEqual(len(specs), 16)
        names = [s['name'] for s in specs]
        for required in ['read_recent', 'search_log', 'remember', 'lookup',
                         'summarize_section', 'expand_summary', 'detect_sessions',
                         'mark_important', 'read_important']:
            self.assertIn(required, names)

    # -- summarize_pending --
    def test_summarize_pending_skips_below_threshold(self):
        for i in range(5):
            self.m.append('user', f'turn{i}')
        called = []
        def stub(entries):
            called.append(entries)
            return 'should not be called'
        result = self.m.summarize_pending(stub, min_pending=10)
        self.assertIsNone(result)
        self.assertEqual(called, [])

    def test_summarize_pending_calls_summarizer(self):
        for i in range(15):
            self.m.append('user', f'turn{i}')
        captured = {}
        def stub(entries):
            captured['n'] = len(entries)
            captured['first'] = entries[0]['content']
            return f'summary of {len(entries)} entries'
        result = self.m.summarize_pending(stub, min_pending=10)
        self.assertIsNotNone(result)
        self.assertEqual(result['covered'], 15)
        self.assertEqual(captured['n'], 15)
        self.assertEqual(captured['first'], 'turn0')
        # Verify summary was actually stored
        summaries = self.m.list_summaries()
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]['content'], 'summary of 15 entries')

    def test_summarize_pending_skips_empty_string(self):
        for i in range(15):
            self.m.append('user', f'turn{i}')
        result = self.m.summarize_pending(lambda e: '', min_pending=10)
        self.assertIsNone(result)
        self.assertEqual(len(self.m.list_summaries()), 0)

    def test_summarize_pending_respects_max_entries(self):
        for i in range(50):
            self.m.append('user', f'turn{i}')
        captured = {}
        def stub(entries):
            captured['n'] = len(entries)
            return 'short'
        result = self.m.summarize_pending(stub, min_pending=10, max_entries=20)
        self.assertEqual(captured['n'], 20)
        self.assertEqual(result['covered'], 20)
        # Should still have 30 unsummarized after
        self.assertEqual(len(self.m.unsummarized_log()), 30)

    # -- context window --
    def test_context_window_empty(self):
        ctx = self.m.build_context_window(char_budget=1000)
        self.assertEqual(ctx['facts'], [])
        self.assertEqual(ctx['summaries'], [])
        self.assertEqual(ctx['recent'], [])

    def test_context_window_respects_budget(self):
        for i in range(20):
            self.m.append('user', 'a' * 50)
        ctx = self.m.build_context_window(char_budget=300, recent_min=2)
        # recent_min=2 guaranteed; rest fills budget
        self.assertGreaterEqual(len(ctx['recent']), 2)
        # Without recent_min override, used_chars should not exceed budget by much
        self.assertLess(ctx['used_chars'], 600)  # generous; recent_min may push slightly over

    def test_context_window_includes_facts_first(self):
        self.m.remember('name', 'Kelvin')
        self.m.remember('project', 'harness')
        for i in range(5):
            self.m.append('user', f't{i}')
        ctx = self.m.build_context_window(char_budget=10000)
        self.assertEqual(len(ctx['facts']), 2)
        self.assertEqual(len(ctx['recent']), 5)

    def test_context_window_important_surfaces(self):
        for i in range(5):
            self.m.append('user', f'normal{i}')
        self.m.append('user', 'KEY DECISION', importance=2)
        for i in range(5):
            self.m.append('user', f'normal{i+5}')
        ctx = self.m.build_context_window(char_budget=10000, important_min=1)
        self.assertEqual(len(ctx['important']), 1)
        self.assertEqual(ctx['important'][0]['content'], 'KEY DECISION')

    # -- importance --
    def test_append_with_importance(self):
        i = self.m.append('user', 'key decision', importance=2)
        rows = self.m.read_important(min_importance=2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['id'], i)

    def test_mark_important_updates(self):
        i = self.m.append('user', 'something')
        self.assertEqual(self.m.read_important(), [])
        self.assertTrue(self.m.mark_important(i, 1))
        self.assertEqual(len(self.m.read_important()), 1)
        # idempotent
        self.assertTrue(self.m.mark_important(i, 2))
        self.assertEqual(self.m.read_important(min_importance=2)[0]['id'], i)
        # missing id returns False
        self.assertFalse(self.m.mark_important(999, 1))

    def test_dispatch_unknown_tool(self):
        r = dispatch_tool(self.m, 'nope', {})
        self.assertFalse(r['ok'])
        self.assertIn('unknown tool', r['error'])

    def test_dispatch_handles_exception(self):
        r = dispatch_tool(self.m, 'remember', {'key': 'k'})  # missing 'value'
        self.assertFalse(r['ok'])
        self.assertIn('KeyError', r['error'])


if __name__ == '__main__':
    unittest.main()
