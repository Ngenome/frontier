"""Sustained-load throughput bench for the LLM text-gen pipeline.

This is the bench the existing gen_dialogue_llm tuning was missing — it
runs for a fixed wall-clock window with a fixed concurrency, records
EVERY request, and aggregates per-endpoint stats. The goal is to find
the saturation point (when per-model 429s start firing) for each
endpoint individually, then for the full pool.

Outputs:
  - state/bench_text/{tag}.json — raw per-request log
  - prints aggregate summary to stdout

Usage:
  python bench_text_gen.py per-endpoint    # Phase 1: each endpoint alone
  python bench_text_gen.py pool-sweep      # Phase 2: vary concurrency on union
  python bench_text_gen.py k-sweep         # Phase 3: vary k (dialogues/req)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from collections import Counter, defaultdict

# Reuse from real generator
from gen_dialogue_llm import (
    PROVIDER_SPECS,
    SYSTEM_PROMPT,
    MULTI_PROMPT_TEMPLATE,
    SCENARIOS,
    _parse_multi,
    _load_cached_endpoints,
    _load_dotenv,
)


def _build_messages(k: int, seed: int) -> list:
    rng = random.Random(seed)
    scenarios = ", ".join(rng.sample(SCENARIOS, min(6, len(SCENARIOS))))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": MULTI_PROMPT_TEMPLATE.format(k=k, scenarios=scenarios)},
    ]


def call(url, api_key, model, k, max_tokens=8192, stream=True,
         deadline=60.0, seed=0):
    """One request. Returns dict with timing + status + dialogues_parsed."""
    msgs = _build_messages(k, seed)
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0.95,
                       "max_tokens": max_tokens, "stream": stream}).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    status = "ok"
    text = ""
    http_code = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=deadline) as resp:
            if stream:
                parts = []
                for raw in resp:
                    if time.time() - t0 > deadline:
                        status = "deadline"
                        break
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
                        pass
                text = "".join(parts)
            else:
                text = json.loads(resp.read())["choices"][0]["message"].get(
                    "content", "")
    except urllib.error.HTTPError as e:
        http_code = e.code
        status = f"http_{e.code}"
        err = e.read()[:200].decode("utf-8", "ignore") if e.code != 429 else None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        status = "timeout" if "timed out" in str(e).lower() else "error"
        err = str(e)[:200]
    except Exception as e:
        status = f"error:{type(e).__name__}"
        err = str(e)[:200]
    dialogues = 0
    if text:
        try:
            dialogues = len(_parse_multi(text))
        except Exception:
            pass
    return {
        "model": model,
        "t_start": t0,
        "latency_s": round(time.time() - t0, 3),
        "status": status,
        "http_code": http_code,
        "text_bytes": len(text.encode()),
        "dialogues_parsed": dialogues,
        "k": k,
        "stream": stream,
        "err": err,
    }


def run_sustained(endpoints, n_workers, duration_s, k, stream=True,
                  deadline=60.0, seed_base=0):
    """Run n_workers each making serial requests for duration_s seconds.
    Each picks a random endpoint per-request from `endpoints`."""
    deadline_t = time.time() + duration_s
    results = []
    lock = Lock()

    def worker(wid):
        seed = seed_base + wid * 10000
        i = 0
        while time.time() < deadline_t:
            ep = random.choice(endpoints)
            name, url, key, model = ep
            r = call(url, key, model, k, stream=stream, deadline=deadline,
                     seed=seed + i)
            r["worker"] = wid
            r["provider"] = name
            with lock:
                results.append(r)
            i += 1

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(worker, w) for w in range(n_workers)]
        for f in as_completed(futures):
            f.result()
    return results


def summarize(results, duration_s, tag=""):
    """Print aggregate stats and per-endpoint breakdown."""
    n = len(results)
    if n == 0:
        print(f"[{tag}] no results")
        return None
    statuses = Counter(r["status"] for r in results)
    dialogues = sum(r["dialogues_parsed"] for r in results)
    ok = [r for r in results if r["status"] == "ok"]
    parseable = [r for r in results if r["dialogues_parsed"] > 0]
    rate_lat = sum(r["latency_s"] for r in ok) / len(ok) if ok else 0
    print(f"\n[{tag}] {duration_s:.0f}s, {n} requests, "
          f"{n*60/duration_s:.1f} req/min, "
          f"{dialogues} dialogues, {dialogues*60/duration_s:.1f} d/min")
    print(f"  status: {dict(statuses)}")
    print(f"  ok+parse: {len(parseable)}/{n} = "
          f"{100*len(parseable)/n:.0f}%; avg ok latency {rate_lat:.1f}s")

    # Per-endpoint
    by_ep = defaultdict(lambda: {"n": 0, "ok": 0, "d": 0, "429": 0,
                                  "timeout": 0, "err": 0, "lat_sum": 0})
    for r in results:
        k = (r["provider"], r["model"])
        b = by_ep[k]
        b["n"] += 1
        if r["status"] == "ok":
            b["ok"] += 1
            b["lat_sum"] += r["latency_s"]
        b["d"] += r["dialogues_parsed"]
        if r["http_code"] == 429:
            b["429"] += 1
        if r["status"] == "timeout":
            b["timeout"] += 1
        if r["status"].startswith("error") or r["status"].startswith("http_") and r["http_code"] != 429:
            b["err"] += 1
    print("\n  per endpoint:")
    rows = []
    for (p, m), b in by_ep.items():
        lat = b["lat_sum"] / b["ok"] if b["ok"] else 0
        rows.append((b["d"]*60/duration_s, b["d"], b["n"], b["429"], b["timeout"],
                     b["err"], lat, p, m))
    rows.sort(reverse=True)
    print(f"  {'d/min':>7}  {'d':>4}  {'n':>4}  {'429':>4}  {'TO':>3}  "
          f"{'err':>3}  {'lat':>5}  endpoint")
    for d_per_min, d, n, c429, to, err, lat, p, m in rows:
        print(f"  {d_per_min:7.1f}  {d:4d}  {n:4d}  {c429:4d}  {to:3d}  "
              f"{err:3d}  {lat:5.1f}  {p}:{m}")
    return {"n": n, "dialogues": dialogues, "d_per_min": dialogues*60/duration_s,
            "by_ep": dict(by_ep), "status_counts": dict(statuses)}


def save_raw(results, tag):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..", "state", "bench_text")
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{tag}.json")
    with open(path, "w") as f:
        json.dump({"results": results}, f, indent=1)
    return path


def cmd_per_endpoint(duration_s=30):
    """Each endpoint alone, 1 worker, find sustained rate."""
    _load_dotenv()
    eps = _load_cached_endpoints()
    if not eps:
        print("no endpoints; warm cache with gen_dialogue_llm first")
        return
    print(f"== Phase 1: per-endpoint sustained rate (1 worker, {duration_s}s each) ==")
    print(f"== {len(eps)} endpoints ==")
    for ep in eps:
        tag = f"p1_{ep[0]}_{ep[3].replace('/', '_').replace(':', '_')}"
        print(f"\n>> {ep[0]} {ep[3]}")
        results = run_sustained([ep], n_workers=1, duration_s=duration_s, k=8)
        summarize(results, duration_s, tag=tag)
        save_raw(results, tag)


def cmd_pool_sweep(duration_s=60, worker_counts=(4, 12, 24, 48)):
    """Vary concurrency on the union of all endpoints."""
    _load_dotenv()
    eps = _load_cached_endpoints()
    if not eps:
        print("no endpoints"); return
    print(f"== Phase 2: pool concurrency sweep, {len(eps)} endpoints, "
          f"{duration_s}s per test ==")
    for n_workers in worker_counts:
        tag = f"p2_w{n_workers}"
        print(f"\n>> n_workers={n_workers}")
        results = run_sustained(eps, n_workers=n_workers,
                                duration_s=duration_s, k=8)
        summarize(results, duration_s, tag=tag)
        save_raw(results, tag)


def cmd_k_sweep(duration_s=60, k_values=(4, 8, 12, 16, 24)):
    """Vary request size k on best concurrency."""
    _load_dotenv()
    eps = _load_cached_endpoints()
    if not eps:
        print("no endpoints"); return
    print(f"== Phase 3: k sweep, {len(eps)} endpoints, 24 workers, "
          f"{duration_s}s per test ==")
    for k in k_values:
        tag = f"p3_k{k}"
        print(f"\n>> k={k}")
        results = run_sustained(eps, n_workers=24,
                                duration_s=duration_s, k=k)
        summarize(results, duration_s, tag=tag)
        save_raw(results, tag)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pool-sweep"
    if cmd == "per-endpoint":
        cmd_per_endpoint()
    elif cmd == "pool-sweep":
        cmd_pool_sweep()
    elif cmd == "k-sweep":
        cmd_k_sweep()
    else:
        print(f"unknown command: {cmd}")
        sys.exit(1)
