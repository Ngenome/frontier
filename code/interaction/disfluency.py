"""Disfluency injection — make clean dialogue text sound like real human speech.

Clean TTS (and clean text) produces clean speech. Real conversation has
fillers, hesitations, restarts, laughs. To get training data with that
texture, we inject disfluency markers into the text BEFORE synthesis:

  - filler starts:  "um," / "uh," / "well," / "so," at clause starts
  - mid-hesitation: "..." inserted between words
  - word restarts:  "I— I think" (false starts)
  - emphasis:       CAPS on an occasional content word
  - nonverbals:     [laugh] / [chuckle] / [sigh] (rendered by Bark and
                    Chatterbox-Turbo; stripped for plain Kokoro)

All rates are tunable. inject() returns a new string. The nonverbal
tags use square brackets — the format Chatterbox-Turbo and Bark accept.
"""
from __future__ import annotations

import random
import re

FILLERS = ["um,", "uh,", "well,", "so,", "you know,", "I mean,", "like,"]
NONVERBALS = ["[laugh]", "[chuckle]", "[sigh]"]


def inject(text: str, rng: random.Random,
           filler_rate: float = 0.25,
           hesitation_rate: float = 0.12,
           restart_rate: float = 0.08,
           emphasis_rate: float = 0.06,
           nonverbal_rate: float = 0.10) -> str:
    """Inject disfluencies into one utterance. Rates are per-opportunity
    probabilities. Returns the modified utterance."""
    words = text.split()
    if not words:
        return text

    # 1. Filler at the start of the utterance
    out = []
    if rng.random() < filler_rate:
        out.append(rng.choice(FILLERS))

    for i, w in enumerate(words):
        # 2. Word restart (false start) — repeat the word with an em-dash
        if rng.random() < restart_rate and len(w) > 2 and w[0].isalpha():
            out.append(f"{w}—")
        # 3. Emphasis — uppercase a content word (len > 3)
        if rng.random() < emphasis_rate and len(w) > 3 and w.isalpha():
            out.append(w.upper())
        else:
            out.append(w)
        # 4. Mid-utterance hesitation
        if rng.random() < hesitation_rate and 0 < i < len(words) - 1:
            out.append("...")

    result = " ".join(out)

    # 5. Nonverbal tag — appended at the end (or after first clause)
    if rng.random() < nonverbal_rate:
        tag = rng.choice(NONVERBALS)
        # place after a comma if there is one, else at the end
        if "," in result:
            parts = result.split(",", 1)
            result = parts[0] + f", {tag}," + parts[1]
        else:
            result = result + f" {tag}"

    return result


def strip_nonverbals(text: str) -> str:
    """Remove [tag] markers — for plain TTS (Kokoro) that would speak them.
    Also cleans up the dangling punctuation/whitespace the removal leaves."""
    text = re.sub(r"\[[a-z]+\]", "", text)
    text = re.sub(r"\s+,", ",", text)        # " ," -> ","
    text = re.sub(r",\s*,", ",", text)       # ", ," -> ","
    text = re.sub(r"\s{2,}", " ", text)      # collapse runs of spaces
    return text.strip(" ,")


def inject_dialogue(utterances: list[str], seed: int = 0, **kw) -> list[str]:
    """Inject disfluencies across a whole dialogue, deterministic per seed."""
    rng = random.Random(seed)
    return [inject(u, rng, **kw) for u in utterances]


if __name__ == "__main__":
    rng = random.Random(42)
    samples = [
        "Hey, did you catch the game last night?",
        "Oh no I actually missed it. Was it good?",
        "It was incredible. They won in the last minute.",
        "I cannot believe I slept through that.",
        "You should have seen it. Everyone was on their feet.",
    ]
    print("=== with disfluencies (for Chatterbox-Turbo / Bark) ===")
    for u in inject_dialogue(samples, seed=42):
        print(f"  {u!r}")
    print()
    print("=== same, stripped for Kokoro ===")
    for u in inject_dialogue(samples, seed=42):
        print(f"  {strip_nonverbals(u)!r}")
