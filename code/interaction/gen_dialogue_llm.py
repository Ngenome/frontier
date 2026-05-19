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
DIALOGUES_PER_REQUEST = 12    # model under-delivers big counts of long items; ask a believable number
MAX_TOKENS = 8192             # cycle-238 bench: most batches finish well under 8k.
                              # was 16384, but the budget forced slow endpoints
                              # to stream forever before hitting the deadline.
RPM_LIMIT = 200               # cycle-238 bench (phase 2): 24 workers
                              # sustain ~36 req/min total without hammering
                              # any single model into 429s. 200 gives plenty
                              # of headroom for bursty starts. The real cap
                              # is per-model on OpenRouter (~20 RPM/model),
                              # which workers self-distribute by picking
                              # endpoints randomly.

# --- Provider config -------------------------------------------------------
# Model slugs and free-tier availability churn; a startup probe drops dead
# ones. NVIDIA slugs below were verified live against GET /v1/models.
# Load-balancing across models is mainly for STYLE DIVERSITY — the 40/min
# rate limit is per-account, so it doesn't multiply throughput.
# Each entry: (name, chat_completions_url, env_var, [model_slugs])
PROVIDER_SPECS = [
    ("openrouter", "https://openrouter.ai/api/v1/chat/completions",
     "OPENROUTER_API_KEY", [
         # Fetched live from GET /api/v1/models with pricing==0; probe drops
         # any that won't serve. Skipped: music (lyria), vision (vl), code-
         # specialized (qwen3-coder), tiny (<3B), and "thinking" variants
         # (slower turns). Kept strong general-instruct chat models across
         # families for STYLE diversity.
         # cycle-238 bench, phase 1: kept endpoints with >=12 d/min single-
         # worker and no 429 floods. Dropped: qwen3-next-80b (0 d, timeouts),
         # glm-4.5-air (0 d), deepseek-v4-flash (12/13 reqs 429'd), minimax
         # (slow, 0d), nemotron-3-super-120b (90s wall — earlier drop).
         "nvidia/nemotron-3-nano-30b-a3b:free",      # 32 d/min — top tier
         "nvidia/nemotron-nano-9b-v2:free",          # 14
         "google/gemma-4-31b-it:free",               # 12
         "google/gemma-4-26b-a4b-it:free",           # 16
         "meta-llama/llama-3.3-70b-instruct:free",   # 10 (slow but produces)
         "openai/gpt-oss-120b:free",                 # 6
         "openai/gpt-oss-20b:free",                  # 8
         "nousresearch/hermes-3-llama-3.1-405b:free",
         "inclusionai/ring-2.6-1t:free",
         "arcee-ai/trinity-large-thinking:free",     # 22
         "baidu/cobuddy:free",                       # 16
         "openrouter/owl-alpha",                     # 8
         "openrouter/free",                          # 16
     ]),
    # Broad NVIDIA candidate list — the startup probe keeps only the ones
    # this account can actually use (a non-accessible model 402/403/404s),
    # so this list can be generous. All slugs verified to exist via
    # GET /v1/models; the probe sorts out which respond.
    ("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions",
     "NVIDIA_API_KEY", [
         # cycle-238 bench phase 1 — kept models that completed >=10 d/min;
         # dropped llama-3.1-70b, qwen3-next, ministral-14b, nemotron-super-49b
         # (all 0 dialogues / timeouts).
         "meta/llama-3.3-70b-instruct",              # 10
         "meta/llama-3.1-8b-instruct",               # 24
         "meta/llama-4-maverick-17b-128e-instruct",  # 16
         "mistralai/mixtral-8x22b-instruct-v0.1",    # 32 — top tier
         "mistralai/mixtral-8x7b-instruct-v0.1",     # 14
         "bytedance/seed-oss-36b-instruct",          # produces some
         "moonshotai/kimi-k2.6",                     # 4 (kept for diversity)
         "abacusai/dracarys-llama-3.1-70b-instruct", # produces some
         # Probe-only candidates (these stay in to find any newly-fast model
         # the probe may re-discover next refresh; if they're dead they get
         # dropped at probe time anyway):
         "mistralai/mistral-7b-instruct-v0.3",
         "google/gemma-3-12b-it",
         "google/gemma-4-31b-it",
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

# Few-shot anchor: LONG example dialogues in XML turn format. The model
# needs coherence over many turns, so the data must be long — and it
# rushes to stubs unless its examples are themselves long. XML <t> tags
# (vs bare "A:"/"B:") are visually distinct from content, so the model
# doesn't leak the delimiter into utterances — measured: 0 leaks vs ~5%.
FEWSHOT_EXAMPLES = """<t s="A">Hi, are you here for the apartment viewing?</t>
<t s="B">Yes, I am. Thanks for meeting me on short notice.</t>
<t s="A">No problem at all. Come on in, let me show you around.</t>
<t s="B">It's brighter than I expected from the photos.</t>
<t s="A">The big windows face east, so you get good morning light.</t>
<t s="B">That's nice. How old is the building?</t>
<t s="A">About fifteen years. The plumbing and wiring were redone five years ago.</t>
<t s="B">Good to know. Is there any storage space?</t>
<t s="A">There's a closet in the hallway and a unit in the basement.</t>
<t s="B">And what about parking?</t>
<t s="A">One assigned spot in the garage comes with the unit.</t>
<t s="B">What's the noise like? I work from home.</t>
<t s="A">It's a quiet building, mostly professionals and a few retirees.</t>
<t s="B">That sounds ideal. When would it be available?</t>
<t s="A">The first of next month. The current tenant already moved out.</t>
<t s="B">What would I need to do to apply?</t>
<t s="A">Fill out the form and we'll run a credit check. A few days.</t>
<t s="B">I'll get started on that tonight. Thanks for the tour.</t>
---
<t s="A">So are we actually doing this trip or not?</t>
<t s="B">I want to, I just don't know if I can afford it right now.</t>
<t s="A">How short are you?</t>
<t s="B">Maybe a couple hundred. Flights went up since we last looked.</t>
<t s="A">What if we drove instead? Split the gas, it'd be way cheaper.</t>
<t s="B">That's a twelve-hour drive though.</t>
<t s="A">We could split it over two days, stop somewhere halfway.</t>
<t s="B">Okay, that's actually not a bad idea. Where would we stop?</t>
<t s="A">There's that town with the hot springs, about six hours in.</t>
<t s="B">Oh, I've always wanted to go there. I'm warming up to this.</t>
<t s="A">And if we drive we can bring more stuff, not worry about baggage.</t>
<t s="B">True. Let me look at my budget again tonight.</t>
<t s="A">No pressure, but I need to know by the weekend to book the cabin.</t>
<t s="B">I'll text you tomorrow. I think I can make the driving version work.</t>
<t s="A">Awesome. This is going to be a good one.</t>
<t s="B">It better be, after all this planning.</t>"""

# System prompt = constant task spec + the few-shot examples baked in.
# Identical on every request, so it's a stable cacheable prefix; only the
# user message (k, scenarios) varies.
SYSTEM_PROMPT = """You write natural, realistic two-person spoken dialogue for speech training data. It must sound like real people talking — contractions, natural rhythm, follow-up questions — and each conversation should develop over many turns with a real arc.

Here are two examples of the EXACT format, style, and length required:

""" + FEWSHOT_EXAMPLES + """

Every conversation you produce must match those examples exactly: every turn wrapped in <t s="A">...</t> or <t s="B">...</t> tags, strictly alternating speakers, one spoken line per turn, and the same LENGTH — 14 to 24 turns. Never write short exchanges. Put ONLY spoken words inside the tags — no narration, no stage directions, no names, no emojis, no XML other than the <t> tags."""

MULTI_PROMPT_TEMPLATE = """Write {k} NEW, DISTINCT spoken conversations following the format, style, and length from your instructions (14-24 turns each, <t s="A">/<t s="B"> tags alternating). Use a DIFFERENT everyday scenario for each; vary them widely. Scenario ideas to draw from: {scenarios}.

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
              max_tokens: int = MAX_TOKENS, timeout: float = 75.0,
              deadline: float = 60.0) -> str:
    """Streaming chat completion, hard-bounded two ways:
      - socket `timeout`: fires if NO bytes arrive for that long (true hang)
      - `deadline`: wall-clock cap on the whole stream (slow trickle)
    A request that hits either just returns what streamed so far —
    _parse_multi is truncation-tolerant. Without these bounds a hung
    stream × retries could grind for ~20 min (observed). reasoning_content
    from reasoning models is ignored; we keep only spoken content."""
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
    start = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if time.time() - start > deadline:
                break  # slow-trickle cap — return partial, parser handles it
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
# <t s="A">...</t> turn tags. Regex-extracted, so a truncated response
# still yields every complete turn before the cut.
_TURN_RE = re.compile(r'<t\s+s\s*=\s*"?([AB])"?\s*>(.*?)</t>', re.S | re.I)
_BAD_UTT_RE = re.compile(r'<|>|\bnarrat|\*|^\s*[\[(]')


def _parse_dialogue(text: str, min_turns: int = 6, max_turns: int = 36) -> list[str]:
    """Extract <t> turns from one conversation chunk. max_turns is generous
    — we WANT long dialogues for long-range coherence training. Rejects the
    whole chunk if any turn looks malformed (leaked tag, narration, blob)."""
    utts = []
    for _spk, raw in _TURN_RE.findall(text):
        utt = raw.strip().strip('"').strip()
        if not utt:
            continue
        if _BAD_UTT_RE.search(utt) or len(utt.split()) > 40:
            return []  # quality reject — plenty of data, afford to be picky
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
               limiter: _RateLimiter, max_retries: int = 2) -> list[list[str]]:
    """One request → up to k dialogues. Retries on a different endpoint.
    With _call_llm hard-bounded at ~90s, 2 retries caps a batch at ~3min."""
    rng = random.Random(req_idx)
    scenarios = ", ".join(rng.sample(SCENARIOS, min(6, len(SCENARIOS))))
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": MULTI_PROMPT_TEMPLATE.format(k=k, scenarios=scenarios)},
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

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)

    def _save(dlgs):
        """Atomic incremental checkpoint — write to a temp file then rename,
        so a crash mid-write can't corrupt the output, and a crash/kill at
        any point keeps everything generated so far. A long run must never
        be all-or-nothing."""
        tmp = out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"source": "llm", "dialogues": dlgs[:n_dialogues]}, f,
                      indent=1)
        os.replace(tmp, out_json)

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
                _save(dialogues)  # crash-safe checkpoint every 5 requests

    dialogues = dialogues[:n_dialogues]
    _save(dialogues)
    turns = sum(len(d) for d in dialogues)
    print(f"[llm] done: {len(dialogues)} dialogues, {turns} turns, "
          f"{time.time()-t0:.0f}s -> {out_json}", flush=True)
    if dialogues:
        print("[llm] sample dialogue:\n  " + "\n  ".join(dialogues[0][:6]),
              flush=True)


if __name__ == "__main__":
    main()
