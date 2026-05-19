"""Pipelined synthesis consumer — watch a growing dialogue-text JSON and
synthesize new dialogues to audio as they appear.

The other half of the producer/consumer pipeline: gen_dialogue_llm.py is
the producer (writes an atomic JSON checkpoint every few requests);
this is the consumer. Instead of "generate all text (hours) THEN
synthesize all", the two overlap — by the time text generation finishes,
the audio is essentially already done.

A single Kokoro process (~2.3 dialogues/sec) easily outpaces LLM text
generation (~0.3 dialogues/sec), so one process never falls behind — no
need for the parallel worker machinery here.

Because the producer writes atomically (temp file + os.replace), the
JSON this reads is always complete and valid, never half-written.

Usage:
  python synth_watch.py <text_json> <out_dir> [skip] [poll_sec]

Stops when the JSON hasn't grown for ~10 poll cycles (producer done).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

from gen_dialogue import synth_dialogue, SR

POLL_SEC_DEFAULT = 30
MAX_IDLE_POLLS = 10  # JSON static this many polls -> assume producer finished


def main():
    text_json = sys.argv[1] if len(sys.argv) > 1 else "data/dialogue_text_llm.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/synth_dialogue_llm"
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    poll_sec = int(sys.argv[4]) if len(sys.argv) > 4 else POLL_SEC_DEFAULT
    # stride/offset let multiple parallel workers split a single growing
    # text JSON: each worker handles dialogues where `i % stride == offset`.
    # When run as a single process, defaults stride=1 offset=0 = everything.
    stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    offset = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    # skip_existing: when restarting on a partly-done corpus or when running
    # a worker that may overlap with another already-done range, skip any
    # dialogues whose output npz is already present. Cheap stat check.
    skip_existing = "skip-existing" in sys.argv[7:]
    os.makedirs(out_dir, exist_ok=True)

    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a")
    voice_a, voice_b = "af_heart", "am_adam"
    # Wrap synthesis in torch.autocast to run ops in FP16 on Ampere Tensor
    # Cores (A10G, A100). model.half() didn't work — Kokoro's pipeline
    # doesn't auto-cast inputs. autocast preserves Float inputs but uses
    # FP16 for heavy ops. Set FRONTIER_KOKORO_FP32=1 to disable.
    use_autocast = os.environ.get("FRONTIER_KOKORO_FP32") != "1"
    if use_autocast:
        print("[watch] kokoro autocast=FP16 enabled", flush=True)
    print(f"[watch] watching {text_json} -> {out_dir} "
          f"(skip={skip}, stride={stride}, offset={offset}, "
          f"skip_existing={skip_existing}, poll {poll_sec}s)", flush=True)

    done = 0
    idle = 0
    n_done_this_worker = 0
    t0 = time.time()
    while True:
        try:
            with open(text_json) as f:
                dialogues = json.load(f)["dialogues"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            # JSON not written yet, or (rarely) caught mid-rotation — wait.
            time.sleep(poll_sec)
            continue

        if len(dialogues) > done:
            new = 0
            for i in range(done, len(dialogues)):
                if i % stride != offset:
                    continue
                gidx = skip + i
                out_path = os.path.join(out_dir, f"dialogue_{gidx:05d}.npz")
                if skip_existing and os.path.exists(out_path):
                    continue
                if use_autocast:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        track_a, track_b, timing = synth_dialogue(
                            pipeline, dialogues[i], voice_a, voice_b)
                else:
                    track_a, track_b, timing = synth_dialogue(
                        pipeline, dialogues[i], voice_a, voice_b)
                if track_a is None:
                    continue
                np.savez(
                    out_path,
                    track_a=track_a, track_b=track_b,
                    transcript="\n".join(dialogues[i]), timing=str(timing),
                )
                new += 1
                n_done_this_worker += 1
            done = len(dialogues)
            if new:
                idle = 0
                print(f"[watch o={offset}] +{new} (total this worker "
                      f"{n_done_this_worker}, {time.time()-t0:.0f}s)",
                      flush=True)
        else:
            idle += 1
            if idle >= MAX_IDLE_POLLS:
                print(f"[watch o={offset}] JSON static for {MAX_IDLE_POLLS} "
                      f"polls — producer done. {n_done_this_worker} "
                      f"dialogues synthesized.", flush=True)
                break
        time.sleep(poll_sec)


if __name__ == "__main__":
    main()
