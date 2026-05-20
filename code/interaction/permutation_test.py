"""Permutation test on eval_v17_text_gt log output.

For each clip i we have whisper_i (model output for prompt_i) and gt_i
(correct continuation for prompt_i). Compute:
  diagonal:    mean CER(whisper_i, gt_i)
  off-diagonal: mean CER(whisper_i, gt_j) for j != i

If diagonal ≈ off-diagonal, model output is independent of input.
If diagonal < off-diagonal, model uses input.

Usage: python permutation_test.py <eval_log.txt> [...]
"""
import re, sys

from analyze_inner_cer import normalize, edit_distance, parse_clips


def cer(a, b):
    return edit_distance(a, b) / max(len(b), 1)


def analyze(path):
    text = open(path).read()
    clips = [(normalize(w), normalize(i), normalize(g))
             for w, i, g in parse_clips(text)]
    clips = [c for c in clips if c[0] and c[2]]
    n = len(clips)
    if n < 4:
        return None
    diag = [cer(clips[i][0], clips[i][2]) for i in range(n)]
    off = []
    for i in range(n):
        for j in range(n):
            if i == j: continue
            off.append(cer(clips[i][0], clips[j][2]))
    diag_m = sum(diag) / len(diag)
    off_m = sum(off) / len(off)
    return n, diag_m, off_m, off_m - diag_m


def main():
    paths = sys.argv[1:]
    if not paths:
        paths = ["state/v18_gt_t05.log", "state/v18_gt_heldout_s1.log",
                 "state/r17_gt_s0.log", "state/r17_gt_s1.log"]
    print(f"{'file':<40} {'n':>3} {'diag':>7} {'off':>7} {'off-diag':>9}")
    print("-" * 70)
    for p in paths:
        try:
            r = analyze(p)
        except FileNotFoundError:
            print(f"{p}: MISSING"); continue
        if r is None:
            print(f"{p}: <4 clips"); continue
        n, d, o, g = r
        print(f"{p:<40} {n:>3} {d:>7.3f} {o:>7.3f} {g:>+9.3f}")


if __name__ == "__main__":
    main()
