'''Multi-needle for v4 (training-free FlexAttention sparse prefill).

Cycle 107 mechanism check: does training-free v4 (cheap head-0 Q·K block-mean
selection) also cause the cycle-77 inversion at 96k? If yes, the mechanism
is purely about top-k attention focus, not the trained selectors per se.
'''
import argparse, json, time, os, sys, random
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v4 import patch_all_v4, restore
from multineedle import run_one as run_multineedle


def gen_trial(seed, n_needles=4):
    rnd = random.Random(seed * 13 + 7)
    pwds = [
        '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                 for _ in range(2))
        for _ in range(n_needles)
    ]
    depths_template = [round((i + 1) / (n_needles + 1), 2) for i in range(n_needles)]
    depths = [round(d + rnd.uniform(-0.04, 0.04), 2) for d in depths_template]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    return pwds, depths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()

    trials = [gen_trial(s) for s in range(args.seeds)]

    base_rows = []
    print('=== BASELINE ===')
    for s, (pwds, depths) in enumerate(trials):
        r = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        print(f'  seed {s}: recall={r["recall"]:.2f} t={r["seconds"]:.1f}s '
              f'ans={r["answer"][:120]!r}')
        base_rows.append(r)

    print('\n=== PATCHED v4 (training-free) ===')
    rows = []
    for s, (pwds, depths) in enumerate(trials):
        originals = patch_all_v4(model, block_size=args.block_size, k_blocks=args.k_blocks)
        try:
            r = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        finally:
            restore(model, originals)
        print(f'  seed {s}: recall={r["recall"]:.2f} t={r["seconds"]:.1f}s '
              f'ans={r["answer"][:120]!r}')
        rows.append({'seed': s, 'baseline': base_rows[s], 'patched': r,
                     'speedup': base_rows[s]['seconds'] / max(r['seconds'], 1e-9)})

    avg_b = sum(r['recall'] for r in base_rows) / len(base_rows)
    avg_p = sum(r['patched']['recall'] for r in rows) / len(rows)
    avg_sp = sum(r['speedup'] for r in rows) / len(rows)
    print(f'\n=== summary ({args.seeds} seeds) ===')
    print(f'  baseline avg: {avg_b:.3f}')
    print(f'  v4 patched:   {avg_p:.3f}')
    print(f'  speedup avg:  {avg_sp:.2f}x')

    if args.out:
        Path(args.out).write_text(json.dumps({
            'length': args.length, 'seeds': args.seeds, 'k_blocks': args.k_blocks,
            'rows': rows, 'avg_baseline_recall': avg_b,
            'avg_patched_recall': avg_p, 'avg_speedup': avg_sp,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
