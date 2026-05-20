"""Compute CER (character error rate) between inner-monologue text and
Whisper-on-generated-audio for each clip in an eval log.

This is the "internal consistency" metric: does the model's text head
match what the model's audio head actually produces (as transcribed
by Whisper)? Lower CER = text channel grounds audio (or at least
echoes it). High CER = text and audio are independent.

Usage: python analyze_inner_cer.py <eval_log.txt> [...]
"""
import re
import sys


def normalize(s: str) -> str:
    """Lowercase, strip non-letters/spaces, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"[^a-z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a: str, b: str) -> int:
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb))
        prev = cur
    return prev[-1]


def parse_clips(text: str):
    """Yield (whisper_text, inner_text) pairs from an eval log."""
    pattern = re.compile(
        r"whisper:\s*['\"](.+?)['\"]\s*\n\s*inner:\s*['\"](.+?)['\"]",
        re.MULTILINE | re.DOTALL,
    )
    for m in pattern.finditer(text):
        yield m.group(1), m.group(2)


def main():
    paths = sys.argv[1:] or [
        "state/v19_text_eval_seeds.log",
    ]
    print(f"{'file':<40} {'n':>4} {'CER_mean':>10} {'CER_med':>10}")
    print("-" * 70)
    for p in paths:
        try:
            text = open(p).read()
        except FileNotFoundError:
            print(f"{p}: MISSING")
            continue
        cers = []
        for w, i in parse_clips(text):
            wn = normalize(w)
            in_ = normalize(i)
            if not wn or not in_:
                continue
            d = edit_distance(in_, wn)
            cers.append(d / max(len(wn), 1))
        if not cers:
            print(f"{p:<40} {0:>4}    no clips parsed")
            continue
        mean = sum(cers) / len(cers)
        srt = sorted(cers)
        med = srt[len(srt) // 2]
        print(f"{p:<40} {len(cers):>4} {mean:>10.3f} {med:>10.3f}")


if __name__ == "__main__":
    main()
