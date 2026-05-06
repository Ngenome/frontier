'''Minimal agent loop showing how to use MemoryTier — provider-agnostic.

Replace the `call_llm` stub with your actual model call (Anthropic, OpenAI, local, etc).
This file demonstrates the *pattern*, not a specific provider integration.
'''
import json
import sys
import time
from pathlib import Path

# Path setup so this can be run as a script from any cwd
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from memory import MemoryTier, tool_specs, dispatch_tool


# ---------------------------------------------------------------------------
# Provider stub — replace with your LLM call.
# Should accept a list of messages + tool specs, return either:
#   {'type': 'text', 'content': '...'}                   when the model emits text
#   {'type': 'tool_use', 'name': '...', 'args': {...}}   when it wants to call a tool
# ---------------------------------------------------------------------------
def call_llm(messages: list[dict], tools: list[dict]) -> dict:
    '''Replace this with your actual LLM call.

    For demo purposes this stub returns a hardcoded sequence so the loop runs
    end-to-end without an API key. In practice this is e.g.
        client.messages.create(model=..., messages=messages, tools=tools)
    and you'd parse the response into the dict shape above.
    '''
    # Walk through a deterministic demo: lookup → respond.
    last = messages[-1]['content'] if messages else ''
    if 'pretend_step' not in call_llm.__dict__:
        call_llm.pretend_step = 0
    step = call_llm.pretend_step
    call_llm.pretend_step += 1

    if step == 0:
        # First turn: model decides to look up the user's name before answering.
        return {'type': 'tool_use', 'name': 'lookup', 'args': {'key': 'user_name'}}
    elif step == 1:
        return {'type': 'text', 'content': f'Hello again, Kelvin! What do you want to work on today?'}
    elif step == 2:
        # User asked something specific; model searches the log
        return {'type': 'tool_use', 'name': 'search_log', 'args': {'query': 'memory architecture', 'limit': 3}}
    elif step == 3:
        return {'type': 'text', 'content': 'You mentioned earlier you were stuck on a memory architecture problem. Let me help you think through it.'}
    else:
        return {'type': 'text', 'content': 'Done.'}


# ---------------------------------------------------------------------------
# Memory-aware prompt builder
# ---------------------------------------------------------------------------
def build_prompt_prefix(mem: MemoryTier, recent_n: int = 10) -> list[dict]:
    '''Construct the always-loaded prefix of the agent's prompt from memory.'''
    messages = []

    # 1. Pinned facts — surface as a system note
    facts = mem.list_facts()
    if facts:
        fact_text = '\n'.join(f"- {f['key']}: {f['value']}" for f in facts)
        messages.append({'role': 'system', 'content': f'Known facts about user/context:\n{fact_text}'})

    # 2. Top-level summaries — provide long-range context
    summaries = sorted(mem.summary_tree(), key=lambda s: -s['level'])[:5]
    if summaries:
        summ_text = '\n'.join(f"- (L{s['level']}) {s['content']}" for s in summaries)
        messages.append({'role': 'system', 'content': f'Earlier context summaries:\n{summ_text}'})

    # 3. Recent log — full fidelity for the last N turns
    for entry in mem.read_recent(recent_n):
        messages.append({'role': entry['role'], 'content': entry['content']})

    return messages


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
def turn(mem: MemoryTier, user_input: str, max_tool_iters: int = 5):
    '''Process one user turn. Returns the assistant's final response.'''
    # Log the user input first so it's in memory immediately.
    mem.append('user', user_input)

    messages = build_prompt_prefix(mem) + [{'role': 'user', 'content': user_input}]
    tools = tool_specs()

    for _ in range(max_tool_iters):
        response = call_llm(messages, tools)

        if response['type'] == 'text':
            # Final answer — log it and return.
            mem.append('assistant', response['content'])
            return response['content']

        elif response['type'] == 'tool_use':
            # Run the tool, feed the result back as a "tool" message.
            tool_result = dispatch_tool(mem, response['name'], response['args'])
            messages.append({'role': 'assistant', 'content': f"<tool_use name={response['name']}>{json.dumps(response['args'])}</tool_use>"})
            messages.append({'role': 'tool', 'name': response['name'], 'content': json.dumps(tool_result)})

        else:
            raise ValueError(f"unknown response type: {response['type']}")

    # If we exhaust tool iterations without a final answer:
    fallback = '(agent exceeded tool-call budget without producing an answer)'
    mem.append('assistant', fallback)
    return fallback


# ---------------------------------------------------------------------------
# Periodic summarization
# ---------------------------------------------------------------------------
def maybe_summarize(mem: MemoryTier, threshold: int = 30):
    '''If the unsummarized log is long enough, ask the LLM (or a stub) to summarize.

    For demo purposes this stub auto-summarizes by string-joining; a real harness
    would call the LLM with a summarization prompt over the unsummarized entries.
    '''
    pending = mem.unsummarized_log(level=1)
    if len(pending) < threshold:
        return None

    start = pending[0]['id']
    end = pending[-1]['id']
    # Real implementation: prompt LLM to summarize. Stub:
    sample = '; '.join(p['content'][:40] for p in pending[:3]) + '...'
    summary_text = f'[stub summary of {len(pending)} entries from #{start}..#{end}: {sample}]'
    sid = mem.summarize_section(start, end, summary_text, level=1)
    return {'summary_id': sid, 'covered': len(pending)}


# ---------------------------------------------------------------------------
# Demo run
# ---------------------------------------------------------------------------
def main():
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False); tmp.close()
    mem = MemoryTier(tmp.name)

    # Seed memory with prior session so we can show recall.
    mem.append('user', 'Hi, my name is Kelvin and I am building an agent harness.')
    mem.append('assistant', 'Got it, I will remember that you are Kelvin.')
    mem.append('user', 'Today I am stuck on a memory architecture problem.')
    mem.remember('user_name', 'Kelvin', source='introduction')
    mem.remember('user_project', 'agent harness')

    print('=== seeded memory ===')
    print(mem.stats())

    print('\n=== turn 1: user says hi ===')
    response = turn(mem, 'hello, are you there?')
    print(f'assistant: {response}')

    print('\n=== turn 2: user references past discussion ===')
    response = turn(mem, 'remember that thing I was stuck on?')
    print(f'assistant: {response}')

    print('\n=== final memory state ===')
    print(mem.stats())
    print(f'\ndb at: {tmp.name}')
    print('inspect with: python -m memory.inspect ' + tmp.name)


if __name__ == '__main__':
    main()
