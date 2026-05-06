'''Real-LLM demo: Qwen2.5-7B-Instruct driving the MemoryTier via tool calls.

Run on a GPU with the frontier conda env. Uses a simple JSON-emit format:
  TOOL: {"name": "<tool_name>", "arguments": {...}}
The harness parses such lines, dispatches to memory tools, feeds results back.

Usage (on the GPU):
  cd ~/frontier-research
  python code/memory/examples/qwen_agent_demo.py

Output: a transcript showing tool calls, memory state changes, and final responses.
'''
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # .../frontier-research/code
sys.path.insert(0, str(ROOT))
from memory import MemoryTier, dispatch_tool, tool_specs

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen2.5-7B-Instruct'
MAX_NEW = 200


def system_prompt(specs):
    tool_lines = '\n'.join(f'  - {s["name"]}({", ".join(s["input_schema"].get("required", []))}): {s["description"]}' for s in specs)
    return (
        'You are a helpful assistant with access to a persistent memory tier.\n'
        'You can call tools by emitting EXACTLY ONE line in this format:\n'
        '  TOOL: {"name": "tool_name", "arguments": {...}}\n'
        'and then STOP. The harness will execute the tool and resume your turn.\n\n'
        f'Available tools:\n{tool_lines}\n\n'
        'Examples:\n'
        '  User: "My name is Sam." → TOOL: {"name": "remember", "arguments": {"key": "name", "value": "Sam"}}\n'
        '  User: "What is my name?" → TOOL: {"name": "lookup", "arguments": {"key": "name"}}\n'
        '  User: "What did we discuss about X?" → TOOL: {"name": "search_log", "arguments": {"query": "X"}}\n\n'
        'When you have all the information you need, respond in plain prose. '
        'Do NOT include both a TOOL line and prose in the same turn.'
    )


def _balance_json_at(text, start):
    '''Parse a balanced JSON object starting at text[start] (must be `{`).'''
    if start >= len(text) or text[start] != '{':
        return None, start
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i+1]), i + 1
                    except json.JSONDecodeError:
                        return None, i + 1
    return None, len(text)


_PREFIX_RE = re.compile(r'\b([A-Z][A-Z_]+)\s*:\s*\{', re.DOTALL)


def parse_tool_call(text, known_tools):
    # Look for any line starting with "TOOL:" or "<TOOLNAME>:" followed by balanced JSON.
    for m in _PREFIX_RE.finditer(text):
        prefix = m.group(1)
        brace_pos = m.end() - 1  # position of `{`
        obj, _ = _balance_json_at(text, brace_pos)
        if not isinstance(obj, dict):
            continue
        if prefix == 'TOOL':
            if 'name' in obj:
                return {'name': obj['name'], 'arguments': obj.get('arguments', {})}, text[:m.start()].strip()
        else:
            tname = prefix.lower()
            if tname in known_tools:
                return {'name': tname, 'arguments': obj}, text[:m.start()].strip()
    return None, text


def build_messages(sys_prompt, mem, user_input, recent_n=10):
    msgs = [{'role': 'system', 'content': sys_prompt}]
    facts = mem.list_facts()
    if facts:
        fact_text = '\n'.join(f'- {f["key"]}: {f["value"]}' for f in facts)
        msgs.append({'role': 'system', 'content': f'Known facts:\n{fact_text}'})
    for r in mem.read_recent(recent_n):
        msgs.append({'role': r['role'], 'content': r['content']})
    msgs.append({'role': 'user', 'content': user_input})
    return msgs


def generate(model, tok, messages):
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tok(text, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    print(f'loading {MODEL}...')
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map='cuda')
    model.eval()
    print(f'loaded; vram={torch.cuda.memory_allocated()/1e9:.2f}GB')

    db = tempfile.NamedTemporaryFile(suffix='.db', delete=False); db.close()
    mem = MemoryTier(db.name)
    print(f'memory db: {db.name}')

    specs = tool_specs()
    sys_prompt = system_prompt(specs)
    known_tools = {s['name'] for s in specs}

    # Pre-seed an OLD session that won't be in the recent window. The agent must use tools
    # (lookup, search_log) to answer questions about it.
    print('=== pre-seeding "previous session" data (not in recent window) ===')
    old_id = mem.append('user', 'Hi! I am Kelvin and I am building an agent harness.')
    mem.append('assistant', 'Got it.')
    mem.append('user', 'My project deadline is next month and I am stuck on memory architecture.')
    mem.append('assistant', 'Understood — memory architecture, deadline next month.')
    mem.remember('user_name', 'Kelvin', source='prior session')
    mem.remember('user_project', 'agent harness', source='prior session')
    print(f'  pre-seeded {mem.stats()["log_count"]} log entries + {mem.stats()["facts_count"]} facts')

    # Turns are a NEW session — recent_n=0 means the model must look up everything.
    turns = [
        'Hi again. Do you know who I am?',
        'What was I working on last time?',
        'I just decided to use SQLite for the memory tier — please remember that.',
    ]

    for user_input in turns:
        print()
        print('USER:', user_input)
        mem.append('user', user_input)

        current_input = user_input
        for iter_n in range(5):
            # recent_n=0 → no prior log in prompt → forces tool use for recall
            messages = build_messages(sys_prompt, mem, current_input, recent_n=0)
            response = generate(model, tok, messages)
            tc, prose = parse_tool_call(response, known_tools)

            if tc is None:
                print('ASSISTANT:', response[:300])
                mem.append('assistant', response)
                break

            print(f'  [iter {iter_n}] tool_call: {tc["name"]}({tc["arguments"]})')
            result = dispatch_tool(mem, tc['name'], tc['arguments'])
            print(f'    -> {json.dumps(result)[:200]}')
            current_input = (
                f'{user_input}\n\n'
                f'(tool {tc["name"]} returned: {json.dumps(result)[:400]})\n'
                'Now please answer the original question, in prose, without another tool call.'
            )

    print()
    print('=== final memory state ===')
    print(mem.stats())
    print(f'\ninspect: python -m memory.inspect {db.name}')


if __name__ == '__main__':
    main()
