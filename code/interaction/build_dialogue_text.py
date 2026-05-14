"""Build raw dialogue text from DailyDialog and dump to JSON.

Decouples text-building (needs HuggingFace `datasets`, only in the
`frontier` env) from synthesis (Chatterbox-Turbo lives in its own
minimal env without `datasets`). Run this once in `frontier`, then both
TTS tiers consume the JSON.

The JSON is a list of dialogues, each a list of raw utterance strings.
Disfluency injection is NOT applied here — each synthesis tier injects
it deterministically (same seed -> same disfluency), so the tiers stay
in sync while Kokoro strips nonverbal tags and Chatterbox keeps them.

Usage:
  python build_dialogue_text.py <n_dialogues> <out_json> [skip]
"""
from __future__ import annotations

import json
import sys

from gen_dialogue import build_dialogues


def main():
    n_dialogues = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    out_json = sys.argv[2] if len(sys.argv) > 2 else "data/dialogue_text.json"
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    print(f"[text] building {n_dialogues} dialogues (skip={skip}) from DailyDialog...",
          flush=True)
    dialogues = build_dialogues(n_dialogues, skip=skip)
    with open(out_json, "w") as f:
        json.dump({"skip": skip, "dialogues": dialogues}, f)
    turns = sum(len(d) for d in dialogues)
    print(f"[text] {len(dialogues)} dialogues, {turns} turns -> {out_json}",
          flush=True)


if __name__ == "__main__":
    main()
