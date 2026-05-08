'''Mistral cross-arch verification: trained selectors on Mistral-7B-Instruct-v0.3 at 32k.

Confirms LOG cycle 70's claim ("0.92 multi-needle, 1.24x speedup") survives recovery.
'''
import argparse, json, time, os, sys, random
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5_mistral, restore
from multineedle import run_one as run_multineedle


def make_password(rnd):
    return '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    for _ in range(2))


def gen_trial(seed, n_needles=4):
    rnd = random.Random(seed * 13 + 7)
    pwds = [make_password(rnd) for _ in range(n_needles)]
    depths = [round((i + 1) / (n_needles + 1) + rnd.uniform(-0.04, 0.04), 2)
              for i in range(n_needles)]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    return pwds, depths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='mistralai/Mistral-7B-Instruct-v0.3')
    p.add_argument('--selectors', default='data/selector/mistral_selectors.pt')
    p.add_argument('--length', type=int, default=32768)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--k-blocks', type=int, default=16)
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

    selectors = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16,
                               nonlinearity='gelu')
    print(f'  loaded {len(selectors)} selectors (Mistral)')

    trials = [gen_trial(s, args.n_needles) for s in range(args.seeds)]

    base_rows = []
    print(f'\n=== BASELINE (dense SDPA) ===')
    for s, (pwds, depths) in enumerate(trials):
        print(f'--- seed {s}: {pwds}, depths={depths} ---')
        torch.cuda.reset_peak_memory_stats()
        r = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        r['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        print(f'[base ] recall={r["recall"]:.2f} t={r["seconds"]:.1f}s peak={r["vram_peak_gb"]:.1f}GB')
        print(f'   ans: {r["answer"][:140]!r}')
        base_rows.append(r)

    print(f'\n=== PATCHED (v5 trained, k_blocks={args.k_blocks}) ===')
    rows = []
    for s, (pwds, depths) in enumerate(trials):
        originals = patch_all_v5_mistral(model, selectors,
                                          block_size=args.block_size,
                                          k_blocks=args.k_blocks)
        try:
            torch.cuda.reset_peak_memory_stats()
            r = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
        finally:
            restore(model, originals)
        r['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        print(f'[patch] seed={s} recall={r["recall"]:.2f} t={r["seconds"]:.1f}s peak={r["vram_peak_gb"]:.1f}GB')
        print(f'   ans: {r["answer"][:140]!r}')
        rows.append({'seed': s, 'baseline': base_rows[s], 'patched': r,
                     'speedup': base_rows[s]['seconds'] / max(r['seconds'], 1e-9)})

    avg_b = sum(r['recall'] for r in base_rows) / len(base_rows)
    avg_p = sum(r['patched']['recall'] for r in rows) / len(rows)
    avg_sp = sum(r['speedup'] for r in rows) / len(rows)
    print(f'\n=== summary across {args.seeds} seeds ===')
    print(f'  baseline avg recall: {avg_b:.2f}')
    print(f'  patched  avg recall: {avg_p:.2f}')
    print(f'  avg speedup:         {avg_sp:.2f}x')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model, 'selectors': args.selectors,
            'length': args.length, 'seeds': args.seeds,
            'k_blocks': args.k_blocks, 'block_size': args.block_size,
            'rows': rows,
            'avg_baseline_recall': avg_b,
            'avg_patched_recall': avg_p,
            'avg_speedup': avg_sp,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
