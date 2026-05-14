"""Parallel sharded Kokoro dialogue generation.

Spawns N worker processes, each loads Kokoro once and synthesizes a
disjoint shard of dialogues. Tests the user's hypothesis that Kokoro's
small footprint + partly-CPU pipeline (phonemization) means multiple
workers overlap CPU/GPU work for real speedup.

Usage:
  python gen_dialogue_parallel.py <source> <out_dir> <n_workers> [skip] [disfluency]

<source> is EITHER an integer (build that many dialogues from DailyDialog)
OR a path to a .json file ({"dialogues": [[utt,...],...]}) — e.g. the
output of gen_dialogue_llm.py or build_dialogue_text.py.

Each worker w handles dialogue indices [w, w+N, w+2N, ...] (strided),
saving dialogue_{global_idx:05d}.npz so there are no filename
collisions. `skip` offsets the saved global index (and, in DailyDialog
mode, the dataset slice) so a run is disjoint from an earlier one.
`disfluency` (1/0) injects um/uh/restarts; nonverbal tags are stripped
since Kokoro can't render them — the saved transcript matches the audio.
"""
from __future__ import annotations

import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np

# Reuse the single-process building blocks
from gen_dialogue import build_dialogues, synth_dialogue, SR
from disfluency import inject_dialogue, strip_nonverbals


def worker(worker_id, n_workers, dialogues, out_dir, base_idx, disfluency, result_q):
    """One worker process: load Kokoro once, synthesize its strided shard."""
    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a")
    voice_a, voice_b = "af_heart", "am_adam"
    t0 = time.time()
    count = 0
    for idx in range(worker_id, len(dialogues), n_workers):
        gidx = base_idx + idx
        utts = dialogues[idx]
        if disfluency:
            # Inject, then strip [laugh]/[sigh] — Kokoro would speak them.
            # Seed by global index: reproducible and disjoint per slice.
            utts = [strip_nonverbals(u) for u in inject_dialogue(utts, seed=gidx)]
        track_a, track_b, timing = synth_dialogue(pipeline, utts, voice_a, voice_b)
        if track_a is None:
            continue
        np.savez(
            os.path.join(out_dir, f"dialogue_{gidx:05d}.npz"),
            track_a=track_a, track_b=track_b,
            transcript="\n".join(utts), timing=str(timing),
        )
        count += 1
    result_q.put((worker_id, count, time.time() - t0))


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "200"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/synth_dialogue_par"
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    skip = int(sys.argv[4]) if len(sys.argv) > 4 else None
    disfluency = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
    os.makedirs(out_dir, exist_ok=True)

    if source.endswith(".json"):
        with open(source) as f:
            blob = json.load(f)
        dialogues = blob["dialogues"]
        if skip is None:
            skip = int(blob.get("skip", 0))
        print(f"[par] loaded {len(dialogues)} dialogues from {source} "
              f"(skip={skip}, disfluency={disfluency})", flush=True)
    else:
        n_dialogues = int(source)
        if skip is None:
            skip = 0
        print(f"[par] building {n_dialogues} dialogues from DailyDialog "
              f"(skip={skip}, disfluency={disfluency})...", flush=True)
        dialogues = build_dialogues(n_dialogues, skip=skip)
    print(f"[par] got {len(dialogues)} dialogues, launching {n_workers} workers",
          flush=True)

    t0 = time.time()
    result_q = mp.Queue()
    procs = []
    for w in range(n_workers):
        p = mp.Process(target=worker,
                       args=(w, n_workers, dialogues, out_dir, skip,
                             disfluency, result_q))
        p.start()
        procs.append(p)
    results = [result_q.get() for _ in range(n_workers)]
    for p in procs:
        p.join()
    total_t = time.time() - t0

    total_count = sum(r[1] for r in results)
    print(f"[par] === {n_workers} workers ===", flush=True)
    for wid, cnt, wt in sorted(results):
        print(f"  worker {wid}: {cnt} dialogues in {wt:.0f}s", flush=True)
    print(f"[par] TOTAL: {total_count} dialogues in {total_t:.0f}s "
          f"= {total_count/total_t:.2f} dialogues/sec", flush=True)
    print(f"[par] (single-process baseline was ~2.3 dialogues/sec)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
