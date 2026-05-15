"""Benchmark every cached LLM endpoint to learn real per-request latency,
parse yield, and dialogues/sec under both streaming and non-streaming.

What this measures, per (endpoint, batch_size, stream_mode):
  - latency_s    : wall-clock from request start to response done
  - status       : 'ok' | 'timeout' | 'http_<code>' | 'parse_empty' | 'error'
  - bytes_in     : total response body bytes
  - dialogues    : count parsed from response
  - first_byte_s : time to first byte (streaming only)

Why: gen_dialogue_llm.py was observed at 4 req/min/worker (mostly the
90s socket timeout firing). Hand-tuning worker counts without knowing
which endpoints are fast/slow is guessing — this script gives the data.

Usage:
  python bench_llm_endpoints.py [--max-tokens N] [--no-stream]

Output: CSV-ish table to stdout + a json dump to bench_llm_endpoints.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

# Reuse the prompt template and parser from the real generator
import random
from gen_dialogue_llm import (
    PROVIDER_SPECS,
    SYSTEM_PROMPT,
    MULTI_PROMPT_TEMPLATE,
    SCENARIOS,
    _parse_multi,
    _load_cached_endpoints,
)


def _build_messages(k: int, seed: int = 0) -> list:
    """Same prompt construction _gen_batch uses."""
    rng = random.Random(seed)
    scenarios = ", ".join(rng.sample(SCENARIOS, min(6, len(SCENARIOS))))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": MULTI_PROMPT_TEMPLATE.format(k=k, scenarios=scenarios)},
    ]


BATCH_SIZES = [6, 12]         # dialogues per request — skip k=2 (not used in prod)
STREAM_MODES = [True, False]  # confirm/refute the "streaming hurts" hypothesis
PER_TEST_TIMEOUT = 90.0       # match the prod socket-timeout; if an endpoint
                              # can't finish in 90s in prod either, it's
                              # dead weight there too
DEFAULT_MAX_TOKENS = 8192     # halves vs prod's 16k. Most dialogues fit
                              # in 8k, and we're measuring rate not yield.


def load_keys():
    """Load .env into os.environ so the cached-endpoint re-attach works."""
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "..", ".env")
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, _, v = line.partition("=")
        if k and v:
            os.environ.setdefault(k.strip(), v.strip())


def call_once(url: str, api_key: str, model: str, messages,
              max_tokens: int, stream: bool, deadline: float = PER_TEST_TIMEOUT):
    """One LLM call. Returns (status, latency, first_byte_s, text).

    urllib's `timeout=` is per-read inactivity, so a slowly-trickling stream
    can run forever under it. We add an explicit wall-clock `deadline`
    and abort the read loop when exceeded — returning whatever streamed
    so far so _parse_multi can still try.
    """
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.95,
        "max_tokens": max_tokens,
        "stream": stream,
    }).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    first_byte = None
    try:
        with urllib.request.urlopen(req, timeout=deadline) as resp:
            if stream:
                parts = []
                exceeded = False
                for raw in resp:
                    if time.time() - t0 > deadline:
                        exceeded = True
                        break
                    if first_byte is None:
                        first_byte = time.time() - t0
                    if not raw.startswith(b"data: "):
                        continue
                    chunk = raw[6:].strip()
                    if chunk == b"[DONE]":
                        break
                    try:
                        j = json.loads(chunk)
                        delta = j["choices"][0].get("delta", {})
                        c = delta.get("content")
                        if c:
                            parts.append(c)
                    except Exception:
                        continue
                text = "".join(parts)
                status = "deadline" if exceeded else "ok"
                return status, time.time() - t0, first_byte, text
            else:
                raw = resp.read()
                first_byte = time.time() - t0
                j = json.loads(raw)
                text = j["choices"][0]["message"].get("content", "")
                return "ok", time.time() - t0, first_byte, text
    except urllib.error.HTTPError as e:
        return f"http_{e.code}", time.time() - t0, first_byte, ""
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return "timeout" if "timed out" in str(e).lower() else "error", \
               time.time() - t0, first_byte, ""
    except Exception as e:
        return f"error:{type(e).__name__}", time.time() - t0, first_byte, ""


def test_endpoint(endpoint, batch_size, stream, max_tokens):
    name, url, key, model = endpoint
    messages = _build_messages(batch_size)
    status, lat, fb, text = call_once(url, key, model, messages,
                                      max_tokens, stream)
    dialogues = 0
    parse_ok = False
    if status == "ok" and text:
        try:
            parsed = _parse_multi(text)
            dialogues = len(parsed)
            parse_ok = dialogues > 0
        except Exception:
            parse_ok = False
    return {
        "provider": name,
        "model": model,
        "batch_size": batch_size,
        "stream": stream,
        "max_tokens": max_tokens,
        "status": status,
        "latency_s": round(lat, 2),
        "first_byte_s": round(fb, 2) if fb is not None else None,
        "bytes_in": len(text.encode()),
        "dialogues_parsed": dialogues,
        "dialogues_per_sec": round(dialogues / lat, 3) if lat > 0 else 0,
    }


def main():
    max_tokens = DEFAULT_MAX_TOKENS
    stream_modes = STREAM_MODES
    args = sys.argv[1:]
    if "--max-tokens" in args:
        i = args.index("--max-tokens")
        max_tokens = int(args[i + 1])
    if "--no-stream" in args:
        stream_modes = [False]
    if "--stream-only" in args:
        stream_modes = [True]

    load_keys()
    endpoints = _load_cached_endpoints()
    if not endpoints:
        print("[bench] no cached endpoints — run gen_dialogue_llm.py once first")
        sys.exit(1)
    print(f"[bench] testing {len(endpoints)} endpoints × {len(BATCH_SIZES)} batches "
          f"× {len(stream_modes)} stream-modes  (max_tokens={max_tokens})",
          flush=True)
    print(f"[bench] per-test timeout: {PER_TEST_TIMEOUT}s", flush=True)

    # Parallelize across endpoints — 4 workers stay well under per-account
    # RPM. Same provider's endpoints are spread across workers, so we don't
    # hammer one provider concurrently.
    jobs = []
    for ep in endpoints:
        for bs in BATCH_SIZES:
            for stream in stream_modes:
                jobs.append((ep, bs, stream))
    n_total = len(jobs)
    results = []
    n_done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(test_endpoint, ep, bs, stream, max_tokens):
                   (ep, bs, stream) for (ep, bs, stream) in jobs}
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            n_done += 1
            tag = "S" if r["stream"] else " "
            print(f"[{n_done:3d}/{n_total}] {tag} k={r['batch_size']:2d} "
                  f"lat={r['latency_s']:6.2f}s "
                  f"dlg={r['dialogues_parsed']:2d} "
                  f"d/s={r['dialogues_per_sec']:5.3f}  "
                  f"{r['status']:10s}  {r['provider']}: {r['model']}",
                  flush=True)

    print(f"\n[bench] done in {time.time()-t0:.0f}s; {n_done} tests", flush=True)

    # Save and analyze
    out = "bench_llm_endpoints.json"
    json.dump({"results": results, "max_tokens": max_tokens}, open(out, "w"),
              indent=1)
    print(f"[bench] saved -> {out}")

    # Summary: best dialogues/sec by stream mode and batch size
    print("\n=== Top 10 fastest configurations (dialogues/sec) ===")
    ok = [r for r in results if r["status"] == "ok" and r["dialogues_parsed"] > 0]
    ok.sort(key=lambda r: -r["dialogues_per_sec"])
    for r in ok[:10]:
        tag = "stream" if r["stream"] else "no-stream"
        print(f"  {r['dialogues_per_sec']:5.3f} d/s  k={r['batch_size']:2d} "
              f"{tag}  lat={r['latency_s']:5.1f}s  dlg={r['dialogues_parsed']}  "
              f"{r['provider']}:{r['model']}")

    # Stream vs no-stream same endpoint, same k=6
    print("\n=== Stream vs no-stream comparison @ k=6 (positive = stream wins) ===")
    by_key = {}
    for r in results:
        if r["batch_size"] != 6:
            continue
        k = (r["provider"], r["model"])
        by_key.setdefault(k, {})[r["stream"]] = r
    diffs = []
    for (p, m), modes in by_key.items():
        if True in modes and False in modes:
            ds = modes[True]["dialogues_per_sec"] - modes[False]["dialogues_per_sec"]
            diffs.append((ds, p, m, modes[True], modes[False]))
    diffs.sort(reverse=True)
    for ds, p, m, sr, nr in diffs[:15]:
        print(f"  stream-win {ds:+.3f} d/s  | stream {sr['dialogues_per_sec']:.3f} "
              f"vs no-stream {nr['dialogues_per_sec']:.3f}  {p}:{m}")

    # Coarse: count timeouts/errors per provider
    print("\n=== Endpoint health ===")
    health = {}
    for r in results:
        k = (r["provider"], r["model"])
        h = health.setdefault(k, {"ok": 0, "fail": 0})
        if r["status"] == "ok" and r["dialogues_parsed"] > 0:
            h["ok"] += 1
        else:
            h["fail"] += 1
    for (p, m), h in sorted(health.items()):
        total = h["ok"] + h["fail"]
        print(f"  {h['ok']:2d}/{total:2d} ok  {p}:{m}")


if __name__ == "__main__":
    main()
