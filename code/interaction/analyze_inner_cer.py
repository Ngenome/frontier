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
    """Yield (whisper, inner, gt) per clip. gt is "" if not present."""
    # Match a [winN] block — non-greedy until next [win or end.
    block_re = re.compile(r"\[win\d+\][^\n]*\n(.*?)(?=\[win\d+\]|\Z)", re.DOTALL)
    field_re = lambda name: re.compile(
        rf"{name}:\s*['\"](.+?)['\"]\s*$", re.MULTILINE | re.DOTALL
    )
    w_re, i_re, g_re = field_re("whisper"), field_re("inner"), field_re("gt")
    for m in block_re.finditer(text):
        body = m.group(1)
        w = (w_re.search(body) or [None, ""])
        i = (i_re.search(body) or [None, ""])
        g = (g_re.search(body) or [None, ""])
        yield (w.group(1) if w[0] else "",
               i.group(1) if i[0] else "",
               g.group(1) if g[0] else "")


def stats(cers):
    if not cers:
        return None
    srt = sorted(cers)
    return sum(cers) / len(cers), srt[len(srt) // 2]


def main():
    paths = sys.argv[1:] or ["state/v19_text_eval_seeds.log"]
    hdr = f"{'file':<36} {'n':>3} "
    hdr += f"{'i<>w mn':>8} {'med':>6}   "
    hdr += f"{'i<>g mn':>8} {'med':>6}   "
    hdr += f"{'w<>g mn':>8} {'med':>6}"
    print(hdr)
    print("-" * len(hdr))
    for p in paths:
        try:
            text = open(p).read()
        except FileNotFoundError:
            print(f"{p}: MISSING")
            continue
        iw, ig, wg = [], [], []
        for w, i, g in parse_clips(text):
            wn, in_, gn = normalize(w), normalize(i), normalize(g)
            if wn and in_:
                iw.append(edit_distance(in_, wn) / max(len(wn), 1))
            if gn and in_:
                ig.append(edit_distance(in_, gn) / max(len(gn), 1))
            if gn and wn:
                wg.append(edit_distance(wn, gn) / max(len(gn), 1))
        s_iw, s_ig, s_wg = stats(iw), stats(ig), stats(wg)
        n = max(len(iw), len(ig), len(wg))
        row = f"{p:<36} {n:>3} "
        for s in (s_iw, s_ig, s_wg):
            if s:
                row += f"{s[0]:>8.3f} {s[1]:>6.3f}   "
            else:
                row += f"{'-':>8} {'-':>6}   "
        print(row.rstrip())


if __name__ == "__main__":
    main()
