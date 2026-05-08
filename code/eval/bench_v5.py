'''Clean speedup benchmark for v5 trained-selector patch.

Loads model + selectors once, runs:
  1. baseline (dense SDPA): warmup + 3 timed iterations
  2. for each k_blocks in --k-list: patch, warmup + 3 timed iterations, restore

Reports median latency per config and median speedup vs baseline. Uses a
fixed multi-needle-style prompt so timing is comparable across configs.

Usage:
  python code/eval/bench_v5.py --length 98304 --k-list 4,6,8,16 \
      --warmup 2 --iters 3 --out logs/bench_v5_96k.json
'''
import argparse, json, time, os, sys
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import build_multi_context, NEEDLE_FMT, QUESTION_MULTI


def make_password(seed):
    import random
    rnd = random.Random(seed)
    return '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    for _ in range(2))


def build_fixed_prompt(tok, length, n_needles=4, seed=0):
    """Same prompt every time — comparable timing across configs."""
    import random
    rnd = random.Random(seed * 13 + 7)
    passwords = [make_password((seed, i)) for i in range(n_needles)]
    depths = [round((i + 1) / (n_needles + 1) + rnd.uniform(-0.04, 0.04), 2)
              for i in range(n_needles)]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    ctx = build_multi_context(length, depths, passwords, tok, seed)
    q = tok(QUESTION_MULTI, add_special_tokens=False, return_tensors='pt').input_ids
    return torch.cat([ctx, q], dim=1).cuda(), passwords


@torch.no_grad()
def time_generate(model, tok, input_ids, max_new=64, iters=3, warmup=2):
    """Warmup `warmup` runs, then time `iters` runs. Return list of seconds."""
    for _ in range(warmup):
        _ = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.time()
        _ = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    return times


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--k-list', default='4,6,8,16')
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--iters', type=int, default=3)
    p.add_argument('--max-new', type=int, default=64)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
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
    print(f'  loaded {len(selectors)} selectors')

    input_ids, passwords = build_fixed_prompt(tok, args.length, args.n_needles, args.seed)
    print(f'  prompt tokens: {input_ids.shape[1]}, passwords: {passwords}')

    # Baseline
    print(f'\n[baseline] warmup={args.warmup}, iters={args.iters}')
    base_times = time_generate(model, tok, input_ids,
                                max_new=args.max_new,
                                iters=args.iters, warmup=args.warmup)
    base_med = median(base_times)
    print(f'  times: {[f"{t:.2f}" for t in base_times]}  median={base_med:.2f}s')

    # Patched at each k
    k_list = [int(x) for x in args.k_list.split(',')]
    rows = []
    for k in k_list:
        print(f'\n[patched k_blocks={k}] warmup={args.warmup}, iters={args.iters}')
        originals = patch_all_v5(model, selectors,
                                  block_size=args.block_size,
                                  k_blocks=k)
        try:
            patch_times = time_generate(model, tok, input_ids,
                                         max_new=args.max_new,
                                         iters=args.iters, warmup=args.warmup)
        finally:
            restore(model, originals)
        med = median(patch_times)
        speedup = base_med / med
        print(f'  times: {[f"{t:.2f}" for t in patch_times]}  median={med:.2f}s  speedup={speedup:.2f}x')
        rows.append({'k_blocks': k, 'times': patch_times, 'median': med, 'speedup': speedup})

    print(f'\n=== summary at length={args.length} ===')
    print(f'  baseline median: {base_med:.2f}s')
    for r in rows:
        print(f'  k_blocks={r["k_blocks"]:>2}: {r["median"]:.2f}s  speedup={r["speedup"]:.2f}x')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model,
            'length': args.length,
            'block_size': args.block_size,
            'warmup': args.warmup,
            'iters': args.iters,
            'max_new': args.max_new,
            'baseline': {'times': base_times, 'median': base_med},
            'patched': rows,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
