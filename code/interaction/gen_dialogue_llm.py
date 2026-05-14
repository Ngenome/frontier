"""LLM-generated dialogue text — unlimited, diverse training data.

DailyDialog is exhausted (~9k dialogues, ~79h synthesized). That is not a
data ceiling: LLMs generate dialogue text on demand, and with scenario-
seeded prompting it's MORE diverse than any single dataset. This script
calls free LLM APIs (OpenRouter / NVIDIA NIM — both OpenAI-compatible),
load-balanced across whichever providers have a key, and writes dialogues
in the JSON format the Kokoro synthesis pipeline already consumes:

    {"source": "llm", "dialogues": [[utt, utt, ...], ...]}

read downstream as blob["dialogues"] (gen_dialogue_parallel.py JSON mode).

RATE LIMITS: NVIDIA NIM free tier is ~40 requests/min. To conserve
requests, each request asks for MANY dialogues at once (DIALOGUES_PER_
REQUEST), and a shared rate limiter spaces requests under the cap.

API keys come from ENV VARS or a gitignored .env (KEY=value lines):
    OPENROUTER_API_KEY   (https://openrouter.ai)
    NVIDIA_API_KEY       (https://build.nvidia.com)

Usage:
  python gen_dialogue_llm.py <n_dialogues> <out_json> [n_threads] [reprobe]

The startup probe (which models actually work) is cached for 12h; pass
'reprobe' to force a refresh.

Stdlib only (urllib) — no dependency on `requests`, runs anywhere.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# --- Tunables --------------------------------------------------------------
# RPM is the real constraint (NVIDIA NIM free tier ~40/min), so each request
# asks for MANY dialogues and we parse whatever fits before the token cap.
# Truncation is fine — _parse_multi drops any incomplete trailing dialogue.
DIALOGUES_PER_REQUEST = 50    # big batch — few-shot examples keep turns long
MAX_TOKENS = 16384            # room for many full 6-12 turn dialogues
RPM_LIMIT = 37                # stay safely under NVIDIA NIM's ~40 req/min

# --- Provider config -------------------------------------------------------
# Model slugs and free-tier availability churn; a startup probe drops dead
# ones. NVIDIA slugs below were verified live against GET /v1/models.
# Load-balancing across models is mainly for STYLE DIVERSITY — the 40/min
# rate limit is per-account, so it doesn't multiply throughput.
# Each entry: (name, chat_completions_url, env_var, [model_slugs])
PROVIDER_SPECS = [
    ("openrouter", "https://openrouter.ai/api/v1/chat/completions",
     "OPENROUTER_API_KEY", [
         "meta-llama/llama-3.3-70b-instruct:free",
         "google/gemini-2.0-flash-exp:free",
         "qwen/qwen-2.5-72b-instruct:free",
     ]),
    # Broad NVIDIA candidate list — the startup probe keeps only the ones
    # this account can actually use (a non-accessible model 402/403/404s),
    # so this list can be generous. All slugs verified to exist via
    # GET /v1/models; the probe sorts out which respond.
    ("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions",
     "NVIDIA_API_KEY", [
         "meta/llama-3.3-70b-instruct",
         "meta/llama-3.1-70b-instruct",
         "meta/llama-3.1-8b-instruct",
         "meta/llama-4-maverick-17b-128e-instruct",
         "mistralai/mixtral-8x22b-instruct-v0.1",
         "mistralai/mixtral-8x7b-instruct-v0.1",
         "mistralai/mistral-7b-instruct-v0.3",
         "mistralai/ministral-14b-instruct-2512",
         "qwen/qwen3-next-80b-a3b-instruct",
         "nvidia/llama-3.3-nemotron-super-49b-v1.5",
         "nvidia/llama-3.1-nemotron-70b-instruct",
         "bytedance/seed-oss-36b-instruct",
         "moonshotai/kimi-k2.6",
         "google/gemma-3-12b-it",
         "google/gemma-4-31b-it",
         "deepseek-ai/deepseek-v4-flash",
         "ai21labs/jamba-1.5-large-instruct",
         "abacusai/dracarys-llama-3.1-70b-instruct",
         "nv-mistralai/mistral-nemo-12b-instruct",
     ]),
]

# Scenario seeds — diversity lever, named in the prompt so the model
# spreads dialogues across them instead of defaulting to small talk.
SCENARIOS = [
    "two friends catching up at a coffee shop",
    "a customer and a barista, with a small mix-up about the order",
    "neighbors chatting over a fence about weekend plans",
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
    "two people on a slightly awkward first date",
    "a hotel guest checking in with a special request",
    "siblings planning a surprise party for a parent",
    "a mechanic explaining a car problem to a worried owner",
    "two strangers chatting on a long train ride",
    "a manager giving an employee feedback in a one-on-one",
]

SYSTEM_PROMPT = (
    "You write natural, realistic two-person spoken dialogue for speech "
    "training data. It must sound like real people talking — contractions, "
    "short turns, natural rhythm. No narration, no stage directions, no "
    "names — just what is said."
)

# Few-shot anchor: concrete examples of the EXACT length/format/style we
# want. Without these, asking for many dialogues at once makes the model
# rush and emit 4-turn stubs; the examples hold it to proper 6-12 turns
# even in a big batch. Input tokens are ~free against our RPM constraint.
FEWSHOT_EXAMPLES = """A: Morning! What can I get started for you?
B: Just a large coffee, room for milk.
A: Sure thing. Anything to eat with that?
B: Maybe one of those blueberry muffins.
A: Good choice, they're fresh out of the oven.
B: Oh perfect. How much all together?
A: That'll be six fifty.
B: Here you go. Keep the change.
---
A: Hey, I noticed you've been doing a lot of work on the yard.
B: Yeah, finally getting around to it. The weeds were taking over.
A: It looks great. What did you plant along the fence?
B: Some lavender and a few rose bushes.
A: Nice. My wife's been wanting to start a garden too.
B: Happy to give her some tips if she wants.
A: She'd love that. I'll send her over this weekend.
B: Sounds good, I'm usually out there in the mornings.
---
A: Thanks for calling support, what seems to be the problem?
B: My laptop won't turn on at all. No lights, nothing.
A: Okay, is it plugged into a working outlet?
B: Yeah, I tried two different outlets already.
A: Can you try holding the power button for thirty seconds?
B: Okay, holding it now... still nothing.
A: Alright, it might be the battery. When did you last replace it?
B: Honestly, never. I've had it about four years.
A: That's likely the issue. Let's get you scheduled for a replacement."""

MULTI_PROMPT_TEMPLATE = """Here are three examples of the EXACT style, length, and format I want:

{examples}

Now write {k} NEW, DISTINCT spoken conversations just like those — same format, same natural style, same length. Use a DIFFERENT everyday scenario for each; vary them widely. Examples of the kind of range to cover: {scenarios}.

Rules for EACH conversation:
- 6 to 12 turns, strictly alternating speakers — do NOT write short 4-turn stubs.
- Each line starts with "A:" or "B:" and contains ONLY spoken words.
- Natural, conversational turns (most 5-20 words). Use contractions.
- No narration, no names, no descriptions, no emojis.

Separate the {k} conversations with a line containing only "---".
Output ONLY the conversations and separators, nothing else."""


# --- Rate limiter ----------------------------------------------------------
class _RateLimiter:
    """Spaces requests across threads to stay under a requests/min cap.
    Each caller reserves a time slot under the lock, then sleeps to it
    outside the lock so network latency still overlaps across threads."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        with self._lock:
            slot = max(time.time(), self._next)
            self._next = slot + self.interval
        delay = slot - time.time()
        if delay > 0:
            time.sleep(delay)


# --- Env / endpoints -------------------------------------------------------
def _load_dotenv() -> str | None:
    """Load KEY=value lines from a gitignored .env (cwd or repo root) into
    os.environ without overwriting already-set vars."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(os.getcwd(), ".env"),
                 os.path.normpath(os.path.join(here, "..", "..", ".env"))):
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v
        return path
    return None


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


# Probing 19 models with slow cold-starts is a 2-4 min tax; cache the
# survivors so only a stale/missing cache triggers a re-probe. Keys are
# NEVER cached — only (name, url, model); the key is re-attached from env.
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           ".llm_models_cache.json")
_CACHE_MAX_AGE = 12 * 3600  # seconds


def _load_cached_endpoints() -> list[tuple] | None:
    if not os.path.isfile(_CACHE_PATH):
        return None
    if time.time() - os.path.getmtime(_CACHE_PATH) > _CACHE_MAX_AGE:
        return None
    try:
        with open(_CACHE_PATH) as f:
            rows = json.load(f)["endpoints"]
    except Exception:
        return None
    # Re-attach keys from env; drop any whose provider key is now missing.
    env_for = {name: env for name, _, env, _ in PROVIDER_SPECS}
    out = []
    for name, url, model in rows:
        key = os.environ.get(env_for.get(name, ""))
        if key:
            out.append((name, url, key, model))
    return out or None


def _save_cached_endpoints(endpoints: list[tuple]) -> None:
    rows = [[name, url, model] for name, url, _, model in endpoints]
    try:
        with open(_CACHE_PATH, "w") as f:
            json.dump({"probed_at": time.time(), "endpoints": rows}, f, indent=1)
    except Exception:
        pass


# --- LLM calls -------------------------------------------------------------
def _call_llm(url: str, api_key: str, model: str, messages: list,
              max_tokens: int = MAX_TOKENS, timeout: float = 300.0) -> str:
    """Streaming chat completion. Big requests (many dialogues) are slow to
    generate; streaming consumes tokens as they arrive instead of blocking
    on one huge response, and truncation is naturally handled — whatever
    streamed before the cut is still parsed. reasoning_content (from
    reasoning models) is ignored; we only keep the spoken content."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.95,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    parts = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices")
            if not choices:
                continue
            piece = choices[0].get("delta", {}).get("content")
            if piece:
                parts.append(piece)
    return "".join(parts)


def _probe_endpoints(endpoints: list[tuple], n_threads: int = 5) -> list[tuple]:
    """One tiny call per endpoint at startup, in parallel. Model slugs and
    free-tier access churn — drop the unusable ones now (a non-accessible
    model 402/403/404s; a slow cold-start may TimeoutError) with a clear
    message instead of silently poisoning the run."""
    probe_msgs = [{"role": "user", "content": "Reply with the single word OK."}]

    def _probe(ep):
        name, url, key, model = ep
        try:
            _call_llm(url, key, model, probe_msgs, max_tokens=5, timeout=60.0)
            return ep, "OK", ""
        except urllib.error.HTTPError as e:
            return ep, "DEAD", f"HTTP {e.code}"
        except Exception as e:
            return ep, "DEAD", type(e).__name__

    alive = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for ep, status, detail in ex.map(_probe, endpoints):
            name, url, key, model = ep
            tail = f"  ({detail})" if detail else ""
            print(f"[llm]   {status:4s}  {name}: {model}{tail}", flush=True)
            if status == "OK":
                alive.append(ep)
    return alive


# --- Parsing ---------------------------------------------------------------
def _parse_dialogue(text: str, min_turns: int = 4, max_turns: int = 14) -> list[str]:
    """Extract alternating A:/B: lines from one conversation chunk."""
    utts = []
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < 3 or line[1] != ":" or line[0].upper() not in ("A", "B"):
            continue
        utt = line[2:].strip().strip('"')
        if utt:
            utts.append(utt)
    if not (min_turns <= len(utts) <= max_turns):
        return []
    return utts


def _parse_multi(text: str) -> list[list[str]]:
    """Split a multi-dialogue response on '---' lines, parse each chunk."""
    out = []
    for chunk in re.split(r"(?m)^\s*-{3,}\s*$", text):
        utts = _parse_dialogue(chunk)
        if utts:
            out.append(utts)
    return out


# --- Generation ------------------------------------------------------------
def _gen_batch(endpoints: list[tuple], req_idx: int, k: int,
               limiter: _RateLimiter, max_retries: int = 4) -> list[list[str]]:
    """One request → up to k dialogues. Retries on a different endpoint."""
    rng = random.Random(req_idx)
    scenarios = ", ".join(rng.sample(SCENARIOS, min(6, len(SCENARIOS))))
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": MULTI_PROMPT_TEMPLATE.format(
             k=k, scenarios=scenarios, examples=FEWSHOT_EXAMPLES)},
    ]
    for attempt in range(max_retries):
        name, url, key, model = rng.choice(endpoints)
        limiter.wait()
        try:
            raw = _call_llm(url, key, model, msgs)
            dials = _parse_multi(raw)
            if dials:
                return dials
        except urllib.error.HTTPError:
            time.sleep(2.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return []


def main():
    n_dialogues = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    out_json = sys.argv[2] if len(sys.argv) > 2 else "data/dialogue_text_llm.json"
    n_threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    dotenv = _load_dotenv()
    if dotenv:
        print(f"[llm] loaded keys from {dotenv}", flush=True)
    endpoints = _endpoints()
    if not endpoints:
        print("[llm] no API keys found. Set OPENROUTER_API_KEY and/or "
              "NVIDIA_API_KEY (env var or a .env file).", flush=True)
        sys.exit(1)

    reprobe = "reprobe" in sys.argv
    cached = None if reprobe else _load_cached_endpoints()
    if cached:
        endpoints = cached
        print(f"[llm] using {len(endpoints)} cached working endpoints "
              f"(pass 'reprobe' to refresh)", flush=True)
    else:
        print(f"[llm] probing {len(endpoints)} candidate endpoints...", flush=True)
        endpoints = _probe_endpoints(endpoints)
        if not endpoints:
            print("[llm] no working endpoints — check model slugs in "
                  "PROVIDER_SPECS against each provider's current free models.",
                  flush=True)
            sys.exit(1)
        _save_cached_endpoints(endpoints)

    n_requests = (n_dialogues + DIALOGUES_PER_REQUEST - 1) // DIALOGUES_PER_REQUEST
    providers = sorted({e[0] for e in endpoints})
    print(f"[llm] {len(endpoints)} working endpoints across {providers}; "
          f"{n_requests} requests x {DIALOGUES_PER_REQUEST} dialogues "
          f"(rate limit {RPM_LIMIT}/min, {n_threads} threads)", flush=True)

    limiter = _RateLimiter(RPM_LIMIT)
    t0 = time.time()
    dialogues = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(_gen_batch, endpoints, i, DIALOGUES_PER_REQUEST,
                             limiter) for i in range(n_requests)]
        for i, fut in enumerate(futures):
            dialogues.extend(fut.result())
            if (i + 1) % 5 == 0 or (i + 1) == n_requests:
                print(f"[llm]   {i+1}/{n_requests} requests, "
                      f"{len(dialogues)} dialogues ({time.time()-t0:.0f}s)",
                      flush=True)

    dialogues = dialogues[:n_dialogues]
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"source": "llm", "dialogues": dialogues}, f, indent=1)
    turns = sum(len(d) for d in dialogues)
    print(f"[llm] done: {len(dialogues)} dialogues, {turns} turns, "
          f"{time.time()-t0:.0f}s -> {out_json}", flush=True)
    if dialogues:
        print("[llm] sample dialogue:\n  " + "\n  ".join(dialogues[0][:6]),
              flush=True)


if __name__ == "__main__":
    main()
