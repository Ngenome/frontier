'''Smoke test for MemoryTier.'''
import json, tempfile
from pathlib import Path
import sys
sys.path.insert(0, '/home/ubuntu/frontier-research/code')
from memory import MemoryTier, tool_specs, dispatch_tool


def main():
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
    tmp.close()
    db_path = tmp.name
    print(f'using temp db: {db_path}')

    m = MemoryTier(db_path)

    # Episodic log
    m.append('user', 'Hi, my name is Kelvin and I am building an agent harness.')
    m.append('assistant', 'Got it. I will remember that you are Kelvin and working on an agent harness.')
    m.append('user', 'I prefer concise responses without bullet points.')
    m.append('assistant', 'Understood — concise, prose responses.')
    m.append('user', 'Today I am stuck on a memory architecture problem.')

    # Structured facts
    m.remember('user_name', 'Kelvin', source='introduction')
    m.remember('user_project', {'name': 'agent harness', 'status': 'in progress'})
    m.remember('user_preferences', {'response_style': 'concise', 'use_bullets': False})

    print()
    print('--- read_recent(3) ---')
    for r in m.read_recent(3):
        print(f"  [{r['role']}] {r['content']}")

    print()
    print('--- search_log("agent") ---')
    for r in m.search_log('agent'):
        print(f"  [{r['role']}] {r['content'][:60]}...")

    print()
    print('--- search_log("memory architecture") ---')
    for r in m.search_log('memory architecture'):
        print(f"  [{r['role']}] {r['content']}")

    print()
    print('--- lookup("user_name") ---')
    print(' ', m.lookup('user_name'))

    print()
    print('--- list_facts() ---')
    for f in m.list_facts():
        print(f'  {f["key"]}: {f["value"]}  (source={f["source"]})')

    print()
    print('--- tool dispatch test ---')
    r = dispatch_tool(m, 'remember', {'key': 'last_task', 'value': 'pivot to memory tier', 'source': 'cycle 25'})
    print('  remember ->', r)
    r = dispatch_tool(m, 'lookup', {'key': 'last_task'})
    print('  lookup   ->', r)
    r = dispatch_tool(m, 'search_log', {'query': 'concise'})
    print('  search   ->', json.dumps(r, indent=2)[:400])
    r = dispatch_tool(m, 'unknown_tool', {})
    print('  unknown  ->', r)

    # v1: hierarchical summaries
    print()
    print('--- v1: hierarchical summaries ---')
    s1 = m.summarize_section(1, 4, 'User introduced as Kelvin, working on agent harness, prefers concise prose responses.', level=1)
    print(f'  level-1 summary id={s1} stored')
    m.append('user', 'I tried the memory tier and it works.')
    m.append('assistant', 'Great. What feature do you want next?')
    m.append('user', 'Hierarchical summaries that I can drill into.')
    s2 = m.summarize_section(6, 8, 'User confirmed memory tier works and asked for hierarchical drill-down.', level=1)
    s3 = m.summarize_section(1, 8, 'Onboarding session: Kelvin building agent harness, validates v0 of memory tier, requests hierarchical summaries.', level=2)
    print(f'  level-1 #{s2} + level-2 #{s3} stored')

    print()
    print('--- list_summaries(level=1) ---')
    for s in m.list_summaries(level=1):
        print(f"  #{s['id']} log[{s['start_log_id']}..{s['end_log_id']}] L{s['level']}: {s['content']}")

    print()
    print('--- search_summaries("agent") ---')
    for s in m.search_summaries('agent'):
        print(f"  #{s['id']} L{s['level']}: {s['content'][:80]}...")

    print()
    print('--- expand_summary(s3 = level-2) ---')
    e = m.expand_summary(s3)
    print(f"  summary: {e['content']}")
    print(f"  covers {len(e['log_entries'])} log entries:")
    for r in e['log_entries']:
        print(f"    [{r['role']}] {r['content'][:60]}")

    print()
    print('--- unsummarized_log() ---')
    m.append('assistant', 'Done — v1 summaries are now in.')
    for r in m.unsummarized_log():
        print(f"  unsummarized #{r['id']}: [{r['role']}] {r['content'][:60]}")

    print()
    print('--- summary_tree (highest level first) ---')
    for s in m.summary_tree():
        print(f"  L{s['level']} #{s['id']} log[{s['start_log_id']}..{s['end_log_id']}]: {s['content'][:60]}...")

    print()
    print('--- v1 tool dispatch ---')
    r = dispatch_tool(m, 'summarize_section', {'start_log_id': 9, 'end_log_id': 9, 'content': 'Final acknowledgement of v1.', 'level': 1})
    print('  summarize_section ->', r)
    r = dispatch_tool(m, 'search_summaries', {'query': 'memory'})
    print('  search_summaries  ->', json.dumps(r, indent=2)[:300])

    print()
    print('--- stats ---')
    print(' ', m.stats())

    print()
    print('--- tool_specs (count) ---')
    print(' ', len(tool_specs()), 'tools registered:', [t['name'] for t in tool_specs()])

    m.close()
    Path(db_path).unlink()


if __name__ == '__main__':
    main()
