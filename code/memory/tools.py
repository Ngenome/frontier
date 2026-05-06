'''Tool-call wrappers for an agent harness.

Each tool returns a JSON-serializable dict so it composes cleanly with most LLM tool-call frameworks.
'''
import time
from .tier import MemoryTier


def tool_specs() -> list[dict]:
    '''OpenAI/Anthropic-style tool specs. Drop into your agent's tool list.'''
    return [
        {
            'name': 'read_recent',
            'description': 'Read the last N entries from the conversation/event log.',
            'input_schema': {
                'type': 'object',
                'properties': {'n': {'type': 'integer', 'description': 'Number of entries (default 10)', 'default': 10}},
                'required': [],
            },
        },
        {
            'name': 'search_log',
            'description': 'Keyword search across the entire conversation log (FTS5). Use to recall when a topic was discussed.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': 'FTS5 query. Supports phrases (""), AND/OR/NOT.'},
                    'limit': {'type': 'integer', 'default': 20},
                },
                'required': ['query'],
            },
        },
        {
            'name': 'whats_new',
            'description': 'Log entries since a given Unix timestamp.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'since_ts': {'type': 'number'},
                    'limit': {'type': 'integer', 'default': 100},
                },
                'required': ['since_ts'],
            },
        },
        {
            'name': 'remember',
            'description': 'Store a structured fact. Overwrites prior value at the same key.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'key': {'type': 'string'},
                    'value': {'description': 'Any JSON-serializable value'},
                    'source': {'type': 'string', 'description': 'Where this fact came from (optional)'},
                },
                'required': ['key', 'value'],
            },
        },
        {
            'name': 'lookup',
            'description': 'Retrieve a structured fact by key. Returns null if missing.',
            'input_schema': {
                'type': 'object',
                'properties': {'key': {'type': 'string'}},
                'required': ['key'],
            },
        },
        {
            'name': 'forget',
            'description': 'Delete a structured fact.',
            'input_schema': {
                'type': 'object',
                'properties': {'key': {'type': 'string'}},
                'required': ['key'],
            },
        },
        {
            'name': 'list_facts',
            'description': 'Return all stored structured facts.',
            'input_schema': {'type': 'object', 'properties': {}, 'required': []},
        },
    ]


def dispatch_tool(memory: MemoryTier, name: str, args: dict) -> dict:
    '''Dispatch a tool call. Returns {ok: bool, result: ..., error?: str}.'''
    try:
        if name == 'read_recent':
            return {'ok': True, 'result': memory.read_recent(args.get('n', 10))}
        elif name == 'search_log':
            return {'ok': True, 'result': memory.search_log(args['query'], args.get('limit', 20))}
        elif name == 'whats_new':
            return {'ok': True, 'result': memory.whats_new(args['since_ts'], args.get('limit', 100))}
        elif name == 'remember':
            memory.remember(args['key'], args['value'], args.get('source'))
            return {'ok': True, 'result': {'stored': args['key']}}
        elif name == 'lookup':
            return {'ok': True, 'result': memory.lookup(args['key'])}
        elif name == 'forget':
            existed = memory.forget(args['key'])
            return {'ok': True, 'result': {'forgotten': args['key'], 'existed': existed}}
        elif name == 'list_facts':
            return {'ok': True, 'result': memory.list_facts()}
        else:
            return {'ok': False, 'error': f'unknown tool: {name}'}
    except Exception as e:
        return {'ok': False, 'error': f'{type(e).__name__}: {e}'}
