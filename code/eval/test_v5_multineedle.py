'''Re-verify the headline result: 16k-trained selectors -> 1.00 multi-needle
recall at 65k Qwen-7B-1M with ~1.50x e2e speedup vs dense.

Runs N seeds of multi-needle (4 passwords at 4 depths) twice per seed:
once dense (baseline), once with v5 trained-selector patch. Same prompt
both times so comparison is fair.

Usage:
  python code/eval/test_v5_multineedle.py --length 65536 --seeds 3 \
      --out logs/v5_multineedle_65k.json
'''
import argparse, json, random, time, os, sys
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))

from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import run_one as run_multineedle


def gen_trial(length, seed, n_needles=4):
    rnd = random.Random(seed * 13 + 7)
    passwords = [
        '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                 for _ in range(2))
        for _ in range(n_needles)
    ]
    depths_template = [round((i + 1) / (n_needles + 1), 2) for i in range(n_needles)]
    depths = [round(d + rnd.uniform(-0.04, 0.04), 2) for d in depths_template]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    return passwords, depths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=65536)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--k-blocks', type=int, default=16)
    p.add_argument('--nonlinearity', default='gelu',
                   help='gelu | relu | none — selector forward variant')
    p.add_argument('--sweep-nonlinearity', action='store_true',
                   help='run all of {gelu, relu, none} for comparison')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f'loading {args.model}...')
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa',
    )
    model.eval()
    print(f'  loaded in {time.time()-t0:.1f}s | vram: {torch.cuda.memory_allocated()/1e9:.2f} GB')

    nl_variants = ['gelu', 'relu', 'none'] if args.sweep_nonlinearity else [args.nonlinearity]

    # Generate trials once so all variants see same prompts.
    trials = [gen_trial(args.length, s, args.n_needles) for s in range(args.seeds)]

    # Baseline first (one run per seed, shared across variants).
    base_rows = []
    print(f'\n=== BASELINE (dense SDPA) ===')
    for s, (passwords, depths) in enumerate(trials):
        print(f'--- seed {s}: passwords={passwords}, depths={depths} ---')
        torch.cuda.reset_peak_memory_stats()
        r_base = run_multineedle(model, tok, args.length, depths, passwords,
                                 max_new=args.max_new)
        r_base['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        print(f'[base ]  recall={r_base["recall"]:.2f} ({len(r_base["found"])}/{len(passwords)}) '
              f't={r_base["seconds"]:5.1f}s peak={r_base["vram_peak_gb"]:.1f}GB')
        print(f'   ans: {r_base["answer"][:140]!r}')
        base_rows.append(r_base)

    # Patched for each nonlinearity variant.
    rows = []
    for nl in nl_variants:
        print(f'\n=== PATCHED nonlinearity={nl} ===')
        selectors = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16,
                                   nonlinearity=nl)
        for s, (passwords, depths) in enumerate(trials):
            originals = patch_all_v5(model, selectors,
                                     block_size=args.block_size,
                                     k_blocks=args.k_blocks)
            try:
                torch.cuda.reset_peak_memory_stats()
                r_patch = run_multineedle(model, tok, args.length, depths, passwords,
                                          max_new=args.max_new)
            finally:
                restore(model, originals)
            r_patch['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
            r_patch['nonlinearity'] = nl
            r_base = base_rows[s]
            print(f'[patch nl={nl} seed={s}]  recall={r_patch["recall"]:.2f} '
                  f'({len(r_patch["found"])}/{len(passwords)}) t={r_patch["seconds"]:5.1f}s')
            print(f'   ans: {r_patch["answer"][:140]!r}')
            rows.append({
                'seed': s,
                'nonlinearity': nl,
                'baseline': r_base,
                'patched': r_patch,
                'speedup': r_base['seconds'] / max(r_patch['seconds'], 1e-9),
            })

    avg_base = sum(r['recall'] for r in base_rows) / len(base_rows)
    print(f'\n=== summary across {args.seeds} seeds ===')
    print(f'  baseline avg recall: {avg_base:.2f}')
    by_nl = {}
    for r in rows:
        by_nl.setdefault(r['nonlinearity'], []).append(r)
    for nl, rs in by_nl.items():
        ar = sum(x['patched']['recall'] for x in rs) / len(rs)
        asp = sum(x['speedup'] for x in rs) / len(rs)
        print(f'  patched nl={nl:>4}: recall={ar:.2f} speedup={asp:.2f}x')
    avg_patch = sum(r['patched']['recall'] for r in rows) / len(rows)
    avg_speedup = sum(r['speedup'] for r in rows) / len(rows)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model,
            'selectors': args.selectors,
            'length': args.length,
            'seeds': args.seeds,
            'n_needles': args.n_needles,
            'block_size': args.block_size,
            'k_blocks': args.k_blocks,
            'rows': rows,
            'avg_baseline_recall': avg_base,
            'avg_patched_recall': avg_patch,
            'avg_speedup': avg_speedup,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
