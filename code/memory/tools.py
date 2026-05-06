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
        {
            'name': 'summarize_section',
            'description': 'Store a summary you (the agent) composed for a span of log entries. Use level=1 for direct rollups of log turns, level=2 for rollups of larger spans, etc.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'start_log_id': {'type': 'integer'},
                    'end_log_id': {'type': 'integer'},
                    'content': {'type': 'string', 'description': 'Your summary text.'},
                    'level': {'type': 'integer', 'default': 1},
                },
                'required': ['start_log_id', 'end_log_id', 'content'],
            },
        },
        {
            'name': 'list_summaries',
            'description': 'List summaries, optionally filtered by level and/or time range.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'level': {'type': 'integer'},
                    'since_ts': {'type': 'number'},
                    'until_ts': {'type': 'number'},
                    'limit': {'type': 'integer', 'default': 50},
                },
                'required': [],
            },
        },
        {
            'name': 'search_summaries',
            'description': 'Keyword search across summary content. Use for fast top-down recall before drilling into raw log entries.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string'},
                    'limit': {'type': 'integer', 'default': 20},
                },
                'required': ['query'],
            },
        },
        {
            'name': 'expand_summary',
            'description': 'Drill down: return the summary plus all log entries it covers.',
            'input_schema': {
                'type': 'object',
                'properties': {'summary_id': {'type': 'integer'}},
                'required': ['summary_id'],
            },
        },
        {
            'name': 'unsummarized_log',
            'description': 'Return log entries NOT yet covered by any summary at the given level (default 1). Use to figure out what new content needs summarizing.',
            'input_schema': {
                'type': 'object',
                'properties': {'level': {'type': 'integer', 'default': 1}},
                'required': [],
            },
        },
        {
            'name': 'detect_sessions',
            'description': 'Return all sessions detected from time gaps in the log. Each session has start/end log ids, timestamps, and entry count. Use to navigate "yesterday\'s conversation" or "the session about X".',
            'input_schema': {
                'type': 'object',
                'properties': {'gap_seconds': {'type': 'number', 'description': 'Time gap that starts a new session (default 7200 = 2 hours)', 'default': 7200}},
                'required': [],
            },
        },
        {
            'name': 'session_log',
            'description': 'Return log entries from a specific session (by index, 0=oldest, -1=most recent).',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'session_idx': {'type': 'integer'},
                    'gap_seconds': {'type': 'number', 'default': 7200},
                },
                'required': ['session_idx'],
            },
        },
        {
            'name': 'mark_important',
            'description': 'Update an existing log entry importance. Use after a key decision, commitment, or surprising signal so it surfaces in future recall.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'log_id': {'type': 'integer'},
                    'importance': {'type': 'integer', 'description': '0=normal, 1=noteworthy, 2=key decision', 'default': 1},
                },
                'required': ['log_id'],
            },
        },
        {
            'name': 'read_important',
            'description': 'Return log entries marked as important. Use to recall key decisions/commitments before answering high-stakes questions.',
            'input_schema': {
                'type': 'object',
                'properties': {
                    'min_importance': {'type': 'integer', 'default': 1},
                    'limit': {'type': 'integer', 'default': 20},
                },
                'required': [],
            },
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
        elif name == 'summarize_section':
            sid = memory.summarize_section(args['start_log_id'], args['end_log_id'], args['content'], args.get('level', 1))
            return {'ok': True, 'result': {'summary_id': sid}}
        elif name == 'list_summaries':
            return {'ok': True, 'result': memory.list_summaries(args.get('level'), args.get('since_ts'), args.get('until_ts'), args.get('limit', 50))}
        elif name == 'search_summaries':
            return {'ok': True, 'result': memory.search_summaries(args['query'], args.get('limit', 20))}
        elif name == 'expand_summary':
            return {'ok': True, 'result': memory.expand_summary(args['summary_id'])}
        elif name == 'unsummarized_log':
            return {'ok': True, 'result': memory.unsummarized_log(args.get('level', 1))}
        elif name == 'detect_sessions':
            return {'ok': True, 'result': memory.detect_sessions(args.get('gap_seconds', 7200))}
        elif name == 'session_log':
            return {'ok': True, 'result': memory.session_log(args['session_idx'], args.get('gap_seconds', 7200))}
        elif name == 'mark_important':
            ok = memory.mark_important(args['log_id'], args.get('importance', 1))
            return {'ok': True, 'result': {'updated': ok}}
        elif name == 'read_important':
            return {'ok': True, 'result': memory.read_important(args.get('min_importance', 1), args.get('limit', 20))}
        else:
            return {'ok': False, 'error': f'unknown tool: {name}'}
    except Exception as e:
        return {'ok': False, 'error': f'{type(e).__name__}: {e}'}
