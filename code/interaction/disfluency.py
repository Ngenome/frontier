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
           filler_rate: float = 0.18,
           hesitation_rate: float = 0.10,
           restart_rate: float = 0.06,
           emphasis_rate: float = 0.04,
           nonverbal_rate: float = 0.08) -> str:
    """Inject disfluencies into one utterance. Rates are now PER-UTTERANCE
    probabilities for the at-most-once features (restart, hesitation),
    not per-word — firing them per-word made them stack into a robotic
    stutter ("have— have a talk— talk"). Returns the modified utterance.

    Per-utterance caps:
      - at most ONE word-restart, only in the first half of the utterance
      - at most ONE mid-utterance hesitation
      - at most ONE emphasised word
    """
    words = text.split()
    if not words:
        return text

    # Decide the at-most-once events up front, so they can't stack.
    restart_i = -1
    if len(words) >= 4 and rng.random() < restart_rate:
        # only restart a real word, and only early in the utterance
        cands = [i for i in range(len(words) // 2)
                 if len(words[i]) > 2 and words[i][0].isalpha()]
        if cands:
            restart_i = rng.choice(cands)

    hesitation_i = -1
    if len(words) >= 5 and rng.random() < hesitation_rate:
        hesitation_i = rng.randint(1, len(words) - 2)

    emphasis_i = -1
    if rng.random() < emphasis_rate:
        cands = [i for i, w in enumerate(words) if len(w) > 3 and w.isalpha()]
        if cands:
            emphasis_i = rng.choice(cands)

    # 1. Filler at the start of the utterance
    out = []
    if rng.random() < filler_rate:
        out.append(rng.choice(FILLERS))

    for i, w in enumerate(words):
        if i == restart_i:
            out.append(f"{w}—")
        out.append(w.upper() if i == emphasis_i else w)
        if i == hesitation_i:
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
