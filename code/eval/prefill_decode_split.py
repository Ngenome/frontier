'''Decompose total inference latency into prefill + per-token decode.

Run model.generate at several max_new values, fit a line. Slope = per-token
decode latency; intercept = prefill latency. Lets us see how much of the
end-to-end time at long context is prefill (sparse) vs decode (dense fallback).
'''
import argparse, json, time, os, sys, random, statistics
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import build_multi_context, QUESTION_MULTI


def make_password(seed):
    rnd = random.Random(seed)
    return '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    for _ in range(2))


def build_prompt(tok, length, n_needles=4, seed=0):
    rnd = random.Random(seed * 13 + 7)
    pwds = [
        '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                 for _ in range(2))
        for _ in range(n_needles)
    ]
    depths = [round((i + 1) / (n_needles + 1) + rnd.uniform(-0.04, 0.04), 2)
              for i in range(n_needles)]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    ctx = build_multi_context(length, depths, pwds, tok, seed)
    q = tok(QUESTION_MULTI, add_special_tokens=False, return_tensors='pt').input_ids
    return torch.cat([ctx, q], dim=1).cuda(), pwds


@torch.no_grad()
def time_generate(model, tok, input_ids, max_new, iters=3, warmup=1):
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
    return statistics.median(times)


def fit_line(xs, ys):
    """Linear regression. Returns (slope, intercept)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den
    intercept = my - slope * mx
    return slope, intercept


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--max-new-list', default='1,16,32,64,128')
    p.add_argument('--prompt-seed', type=int, default=0)
    p.add_argument('--k-blocks', type=int, default=4)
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

    input_ids, pwds = build_prompt(tok, args.length, 4, args.prompt_seed)
    print(f'  prompt: {input_ids.shape[1]} tokens')

    max_news = [int(x) for x in args.max_new_list.split(',')]

    print(f'\n=== BASELINE (dense SDPA) ===')
    base_times = {}
    for mn in max_news:
        med = time_generate(model, tok, input_ids, mn)
        base_times[mn] = med
        print(f'  max_new={mn:>4}: {med:5.2f} s')
    base_slope, base_intercept = fit_line(max_news, [base_times[mn] for mn in max_news])
    print(f'  fit: prefill={base_intercept:.2f}s, decode={base_slope*1000:.1f} ms/tok')

    print(f'\n=== PATCHED (v5, k_blocks={args.k_blocks}) ===')
    originals = patch_all_v5(model, selectors, block_size=128, k_blocks=args.k_blocks)
    try:
        patch_times = {}
        for mn in max_news:
            med = time_generate(model, tok, input_ids, mn)
            patch_times[mn] = med
            print(f'  max_new={mn:>4}: {med:5.2f} s')
        patch_slope, patch_intercept = fit_line(max_news, [patch_times[mn] for mn in max_news])
        print(f'  fit: prefill={patch_intercept:.2f}s, decode={patch_slope*1000:.1f} ms/tok')
    finally:
        restore(model, originals)

    print(f'\n=== ANALYSIS ===')
    print(f'  Baseline:   prefill={base_intercept:.2f}s   decode={base_slope*1000:.1f}ms/tok')
    print(f'  Patched:    prefill={patch_intercept:.2f}s   decode={patch_slope*1000:.1f}ms/tok')
    print(f'  Prefill speedup: {base_intercept / patch_intercept:.2f}×')
    print(f'  Decode speedup:  {base_slope / patch_slope:.2f}×')
    print()
    print(f'  At max_new=64: baseline = {base_intercept + 64*base_slope:.2f}s, '
          f'patched = {patch_intercept + 64*patch_slope:.2f}s, '
          f'speedup = {(base_intercept + 64*base_slope)/(patch_intercept + 64*patch_slope):.2f}×')
    print(f'  Decode fraction of patched at max_new=64: '
          f'{64 * patch_slope / (patch_intercept + 64 * patch_slope) * 100:.0f}%')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model,
            'length': args.length,
            'k_blocks': args.k_blocks,
            'max_news': max_news,
            'baseline_times': base_times,
            'baseline_prefill': base_intercept,
            'baseline_decode_per_tok': base_slope,
            'patched_times': patch_times,
            'patched_prefill': patch_intercept,
            'patched_decode_per_tok': patch_slope,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
