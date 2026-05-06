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
