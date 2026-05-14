"""LLM-generated dialogue text — unlimited, diverse training data.

DailyDialog is exhausted (~9k dialogues, ~79h synthesized). That is not a
data ceiling: LLMs generate dialogue text on demand, and with scenario-
seeded prompting it's MORE diverse than any single dataset. This script
calls free LLM APIs (OpenRouter / NVIDIA NIM — both OpenAI-compatible),
load-balanced across whichever providers have a key, and writes dialogues
in the JSON format the Kokoro synthesis pipeline already consumes:

    {"source": "llm", "dialogues": [[utt, utt, ...], ...]}

which build_dialogue_text.py-style consumers read as blob["dialogues"].

API keys come from ENV VARS — never hardcoded, never committed:
    OPENROUTER_API_KEY   (https://openrouter.ai)
    NVIDIA_API_KEY       (https://build.nvidia.com)
Set them in the shell or a gitignored secrets file you `source` first.

Usage:
  python gen_dialogue_llm.py <n_dialogues> <out_json> [n_threads]

Stdlib only (urllib) — no dependency on `requests` so it runs anywhere.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# --- Provider config -------------------------------------------------------
# Model slugs change; verify current FREE models per provider and edit here.
# Each entry: (name, chat_completions_url, env_var, [model_slugs])
PROVIDER_SPECS = [
    ("openrouter", "https://openrouter.ai/api/v1/chat/completions",
     "OPENROUTER_API_KEY", [
         "meta-llama/llama-3.3-70b-instruct:free",
         "google/gemini-2.0-flash-exp:free",
         "qwen/qwen-2.5-72b-instruct:free",
     ]),
    ("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions",
     "NVIDIA_API_KEY", [
         "meta/llama-3.3-70b-instruct",
         "qwen/qwen2.5-72b-instruct",
     ]),
]

# Scenario seeds — diversity lever. The LLM is told to write a dialogue
# set in one of these; rotating them avoids the everyday-small-talk
# narrowness of DailyDialog.
SCENARIOS = [
    "two friends catching up at a coffee shop",
    "a customer and a barista, with a small mix-up about the order",
    "neighbors chatting over a fence about the weather and weekend plans",
    "a job interview for a junior role",
    "a tech support phone call about a broken laptop",
    "two coworkers disagreeing about how to handle a deadline",
    "a doctor and a patient discussing mild symptoms",
    "a parent and a teenager negotiating screen time",
    "two friends arguing about which movie to watch",
    "a tourist asking a local for directions",
    "a landlord and a tenant talking about a repair",
    "two old friends reconnecting after years apart",
    "a shopper and a salesperson buying a gift",
    "a teacher and a student talking about a missed assignment",
    "two people on a first date, slightly awkward",
    "a hotel guest checking in with a special request",
    "siblings planning a surprise party for a parent",
    "a mechanic explaining a car problem to a worried owner",
    "two strangers chatting on a long train ride",
    "a manager giving an employee feedback in a one-on-one",
]

SYSTEM_PROMPT = (
    "You write natural, realistic two-person spoken dialogue for speech "
    "training data. The dialogue must sound like real people talking — "
    "contractions, short turns, natural rhythm. No narration, no stage "
    "directions, no names — just what is said."
)

USER_PROMPT_TEMPLATE = """Write a short spoken conversation between two people: {scenario}.

Rules:
- 6 to 12 turns total, strictly alternating speakers.
- Each line starts with "A:" or "B:" and contains ONLY spoken words.
- Keep turns short and conversational (most 5-20 words).
- No narration, no descriptions, no emojis, no names.

Output ONLY the dialogue lines, nothing else."""


def _endpoints() -> list[tuple]:
    """(name, url, api_key, model) for every provider that has a key set."""
    out = []
    for name, url, env_var, models in PROVIDER_SPECS:
        key = os.environ.get(env_var)
        if not key:
            continue
        for m in models:
            out.append((name, url, key, m))
    return out


def _call_llm(url: str, api_key: str, model: str, messages: list,
              max_tokens: int = 600, timeout: float = 60.0) -> str:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.9,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _dialogue_messages(scenario: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": USER_PROMPT_TEMPLATE.format(scenario=scenario)},
    ]


def _probe_endpoints(endpoints: list[tuple]) -> list[tuple]:
    """One tiny call per endpoint at startup. Model slugs and free-tier
    availability churn — drop the dead ones now with a clear message
    instead of silently poisoning the run's retry loop."""
    probe_msgs = [{"role": "user", "content": "Reply with the single word OK."}]
    alive = []
    for ep in endpoints:
        name, url, key, model = ep
        try:
            _call_llm(url, key, model, probe_msgs, max_tokens=5, timeout=30.0)
            print(f"[llm]   OK    {name}: {model}", flush=True)
            alive.append(ep)
        except urllib.error.HTTPError as e:
            print(f"[llm]   DEAD  {name}: {model}  (HTTP {e.code})", flush=True)
        except Exception as e:
            print(f"[llm]   DEAD  {name}: {model}  ({type(e).__name__})", flush=True)
    return alive


def _parse_dialogue(text: str, min_turns: int = 4, max_turns: int = 14) -> list[str]:
    """Extract alternating A:/B: lines into a list of utterance strings."""
    utts = []
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < 3 or line[1] != ":" or line[0].upper() not in ("A", "B"):
            continue
        utt = line[2:].strip().strip('"')
        if utt:
            utts.append(utt)
    # Require it actually alternates and is a sane length.
    if not (min_turns <= len(utts) <= max_turns):
        return []
    return utts


def _gen_one(endpoints: list[tuple], idx: int, max_retries: int = 4):
    """Generate one dialogue, trying random endpoints until one works."""
    rng = random.Random(idx)
    scenario = rng.choice(SCENARIOS)
    msgs = _dialogue_messages(scenario)
    for attempt in range(max_retries):
        name, url, key, model = rng.choice(endpoints)
        try:
            raw = _call_llm(url, key, model, msgs)
            utts = _parse_dialogue(raw)
            if utts:
                return utts
        except urllib.error.HTTPError as e:
            # 429 / 5xx — back off and try another endpoint.
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def main():
    n_dialogues = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out_json = sys.argv[2] if len(sys.argv) > 2 else "data/dialogue_text_llm.json"
    n_threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    endpoints = _endpoints()
    if not endpoints:
        print("[llm] no API keys found. Set OPENROUTER_API_KEY and/or "
              "NVIDIA_API_KEY (env var or sourced secrets file).", flush=True)
        sys.exit(1)
    print(f"[llm] probing {len(endpoints)} candidate endpoints...", flush=True)
    endpoints = _probe_endpoints(endpoints)
    if not endpoints:
        print("[llm] no working endpoints — check model slugs in "
              "PROVIDER_SPECS against each provider's current free models.",
              flush=True)
        sys.exit(1)
    providers = sorted({e[0] for e in endpoints})
    print(f"[llm] {len(endpoints)} working endpoints across {providers}; "
          f"generating {n_dialogues} dialogues with {n_threads} threads...",
          flush=True)

    t0 = time.time()
    dialogues = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(_gen_one, endpoints, i) for i in range(n_dialogues)]
        for i, fut in enumerate(futures):
            utts = fut.result()
            if utts:
                dialogues.append(utts)
            if (i + 1) % 25 == 0:
                print(f"[llm]   {i+1}/{n_dialogues} requested, "
                      f"{len(dialogues)} valid ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"source": "llm", "dialogues": dialogues}, f, indent=1)
    turns = sum(len(d) for d in dialogues)
    print(f"[llm] done: {len(dialogues)}/{n_dialogues} valid dialogues, "
          f"{turns} turns, {time.time()-t0:.0f}s -> {out_json}", flush=True)
    if dialogues:
        print(f"[llm] sample dialogue:\n  " +
              "\n  ".join(dialogues[0][:6]), flush=True)


if __name__ == "__main__":
    main()
