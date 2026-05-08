'''Smoke test for sparse_attn_patch_v5: load 16k-trained selectors, run
single-needle baseline vs patched at a target context, compare timing
and accuracy.

Usage:
  python -m code.eval.test_v5_smoke --length 32768 --depth 0.5 --seed 0
  python -m code.eval.test_v5_smoke --length 65536 --depth 0.5 --seed 0
'''
import argparse, json, time, os, sys
from pathlib import Path
import torch

# Make sibling modules importable when invoked as a script.
sys.path.insert(0, os.path.dirname(__file__))

from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from needle import run_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=32768)
    p.add_argument('--depth', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--k-blocks', type=int, default=16)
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

    print(f'loading selectors from {args.selectors}...')
    selectors = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16)
    print(f'  loaded {len(selectors)} selectors')

    seed_h = hash((args.length, args.depth, args.seed)) & 0xFFFF

    # --- Baseline (dense SDPA) ---
    print(f'\n[baseline] L={args.length} d={args.depth} seed={args.seed}')
    torch.cuda.reset_peak_memory_stats()
    r_base = run_one(model, tok, args.length, args.depth, seed_h, max_new_tokens=24)
    r_base['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
    print(f'  tok={r_base["tokens"]:>6} t={r_base["seconds"]:5.2f}s correct={r_base["correct"]} '
          f'peak_vram={r_base["vram_peak_gb"]:.2f}GB | ans={r_base["answer"]!r}')

    # --- Patched (v5 trained selectors) ---
    print(f'\n[v5 patched] block_size={args.block_size} k_blocks={args.k_blocks}')
    originals = patch_all_v5(model, selectors,
                              block_size=args.block_size,
                              k_blocks=args.k_blocks)
    try:
        torch.cuda.reset_peak_memory_stats()
        r_patch = run_one(model, tok, args.length, args.depth, seed_h, max_new_tokens=24)
    finally:
        restore(model, originals)
    r_patch['vram_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
    print(f'  tok={r_patch["tokens"]:>6} t={r_patch["seconds"]:5.2f}s correct={r_patch["correct"]} '
          f'peak_vram={r_patch["vram_peak_gb"]:.2f}GB | ans={r_patch["answer"]!r}')

    speedup = r_base['seconds'] / max(r_patch['seconds'], 1e-9)
    print(f'\n=== summary ===')
    print(f'  baseline:  {r_base["seconds"]:.2f}s correct={r_base["correct"]}')
    print(f'  v5 patched:{r_patch["seconds"]:.2f}s correct={r_patch["correct"]}')
    print(f'  speedup:   {speedup:.2f}x')

    if args.out:
        result = {
            'model': args.model,
            'selectors': args.selectors,
            'length': args.length,
            'depth': args.depth,
            'seed': args.seed,
            'block_size': args.block_size,
            'k_blocks': args.k_blocks,
            'baseline': r_base,
            'patched': r_patch,
            'speedup': speedup,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
