'''Re-grade existing multineedle / needle JSON results with multiple eval levels.

Strict:  password.upper() in answer.upper()         (matches multineedle.py)
Lenient: stripped non-alphanumeric, target stripped substring of answer stripped
         (forgives dash misplacement: "KSGW-LB44" matches "KSG-WLB44")
Char:    longest common substring length / target length, ignoring dashes
         (a partial-credit float in [0,1])

Usage:
  python code/eval/regrade.py logs/v5_multineedle_96k_5seeds.json
'''
import argparse, json, re, sys
from pathlib import Path


def strip_alnum(s: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', s.upper())


def strict_match(answer: str, password: str) -> bool:
    return password.upper() in answer.upper()


def lenient_match(answer: str, password: str) -> bool:
    """Allow dashes to move: match if stripped target is a substring of stripped answer."""
    return strip_alnum(password) in strip_alnum(answer)


def char_overlap(answer: str, password: str) -> float:
    """Longest run of contiguous correct chars in answer matching password (ignoring dashes)."""
    target = strip_alnum(password)
    cand = strip_alnum(answer)
    best = 0
    for start in range(len(cand) - len(target) + 1):
        match = sum(1 for i, c in enumerate(target) if start + i < len(cand)
                    and cand[start + i] == c)
        best = max(best, match)
    return best / len(target)


def grade_row(passwords, answer):
    """Returns (strict_recall, lenient_recall, mean_char_overlap)."""
    n = len(passwords)
    s = sum(1 for p in passwords if strict_match(answer, p)) / n
    l = sum(1 for p in passwords if lenient_match(answer, p)) / n
    c = sum(char_overlap(answer, p) for p in passwords) / n
    return s, l, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument('json_path')
    args = p.parse_args()

    data = json.loads(Path(args.json_path).read_text())
    rows = data.get('rows', [])

    by_kind = {}  # kind -> list of (s, l, c)
    for r in rows:
        # multineedle JSON has either 'baseline'/'patched' subdicts or flat 'recall'
        if 'baseline' in r and 'patched' in r:
            for kind in ['baseline', 'patched']:
                sub = r[kind]
                pwds = sub['passwords']
                ans = sub['answer']
                key = kind
                if 'nonlinearity' in sub:
                    key = f'{kind}_{sub["nonlinearity"]}'
                by_kind.setdefault(key, []).append(grade_row(pwds, ans))
        else:
            pwds = r['passwords']
            ans = r['answer']
            by_kind.setdefault('all', []).append(grade_row(pwds, ans))

    print(f'{args.json_path}')
    print(f'{"kind":<24} {"strict":>8} {"lenient":>8} {"char_avg":>9}')
    for kind, scores in by_kind.items():
        avg_s = sum(s for s, _, _ in scores) / len(scores)
        avg_l = sum(l for _, l, _ in scores) / len(scores)
        avg_c = sum(c for _, _, c in scores) / len(scores)
        print(f'{kind:<24} {avg_s:>8.3f} {avg_l:>8.3f} {avg_c:>9.3f}')


if __name__ == '__main__':
    main()
