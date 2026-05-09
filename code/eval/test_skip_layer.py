'''Test "skip a specific layer" — keep that layer dense while patching all others.

Cycle 95 showed layer 1's selector has recall@4 = 0.000 across all 6 configs
(it picks the same fixed positions regardless of needles). Hypothesis: layer 1's
sparse attention isn't doing retrieval; if we leave it dense, multi-needle
quality should be unchanged. If quality drops, layer 1 is doing something
beyond what we measured.

Sweeps a list of layers-to-skip, runs multineedle at given context.
'''
import argparse, json, time, os, sys, random
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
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
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--skip-layers', default='', help='comma-separated layer indices to skip')
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    skip_set = set(int(x) for x in args.skip_layers.split(',') if x.strip())
    print(f'Skipping layers: {sorted(skip_set)}')

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()
    print(f'  vram: {torch.cuda.memory_allocated()/1e9:.2f} GB')

    sels_full = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16,
                                nonlinearity='gelu')
    sels_used = {li: s for li, s in sels_full.items() if li not in skip_set}
    print(f'  patching {len(sels_used)} layers; skipping {len(skip_set)}')

    trials = [gen_trial(s) for s in range(args.seeds)]
    rows = []
    for s, (pwds, depths) in enumerate(trials):
        print(f'\n--- seed {s}: pwds={pwds} ---')

        # Baseline (dense everywhere)
        torch.cuda.reset_peak_memory_stats()
        r_b = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        print(f'[base ] recall={r_b["recall"]:.2f} t={r_b["seconds"]:.1f}s')

        # Patched (with skip)
        originals = patch_all_v5(model, sels_used, block_size=128, k_blocks=args.k_blocks)
        try:
            r_p = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        finally:
            restore(model, originals)
        print(f'[patch] recall={r_p["recall"]:.2f} t={r_p["seconds"]:.1f}s')
        print(f'   ans: {r_p["answer"][:140]!r}')

        rows.append({'seed': s, 'baseline': r_b, 'patched': r_p,
                     'speedup': r_b['seconds'] / max(r_p['seconds'], 1e-9)})

    avg_b = sum(r['baseline']['recall'] for r in rows) / len(rows)
    avg_p = sum(r['patched']['recall'] for r in rows) / len(rows)
    avg_sp = sum(r['speedup'] for r in rows) / len(rows)
    print(f'\n=== summary (skip {sorted(skip_set)}) ===')
    print(f'  baseline avg: {avg_b:.3f}')
    print(f'  patched  avg: {avg_p:.3f}')
    print(f'  speedup avg:  {avg_sp:.2f}x')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'skip_layers': sorted(skip_set),
            'length': args.length, 'seeds': args.seeds, 'k_blocks': args.k_blocks,
            'rows': rows,
            'avg_baseline_recall': avg_b,
            'avg_patched_recall': avg_p,
            'avg_speedup': avg_sp,
        }, indent=2))


if __name__ == '__main__':
    main()
