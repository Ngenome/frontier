'''Quantify bf16 nondeterminism: same prompt, N runs, measure char_avg variance
for dense baseline vs trained-selector patched.

Cycles 78-79 noted incidentally: dense baseline gave char_avg ∈ {0.78, 0.84,
0.94, 0.96} across 4 separate invocations of the same prompt; patched stayed
exactly at 0.975. This script measures the effect within a single session.
'''
import argparse, json, statistics, time, os, sys, random
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import build_multi_context, QUESTION_MULTI
from regrade import grade_row


def make_password(seed):
    rnd = random.Random(seed)
    return '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    for _ in range(2))


def build_prompt(tok, length, n_needles=4, seed=0):
    rnd = random.Random(seed * 13 + 7)
    pwds = [make_password((seed, i)) for i in range(n_needles)]
    depths = [round((i + 1) / (n_needles + 1) + rnd.uniform(-0.04, 0.04), 2)
              for i in range(n_needles)]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    ctx = build_multi_context(length, depths, pwds, tok, seed)
    q = tok(QUESTION_MULTI, add_special_tokens=False, return_tensors='pt').input_ids
    return torch.cat([ctx, q], dim=1).cuda(), pwds


@torch.no_grad()
def run_n(model, tok, input_ids, pwds, n_runs=10, max_new=160):
    """Run same input N times, return list of (answer, char_avg)."""
    out = []
    for i in range(n_runs):
        torch.cuda.synchronize()
        t0 = time.time()
        out_ids = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        dt = time.time() - t0
        ans = tok.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        s, l, c = grade_row(pwds, ans)
        out.append({'run': i, 'answer': ans[:200], 'strict': s, 'lenient': l, 'char_avg': c,
                    'seconds': dt})
    return out


def stats(rows, key):
    xs = [r[key] for r in rows]
    return {
        'mean': statistics.mean(xs),
        'stdev': statistics.stdev(xs) if len(xs) > 1 else 0.0,
        'min': min(xs),
        'max': max(xs),
        'n_unique': len(set(round(x, 4) for x in xs)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--n-runs', type=int, default=10)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--prompt-seed', type=int, default=1,
                   help='which fixed prompt to use (one prompt only — measures intra-prompt nondeterminism)')
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--max-new', type=int, default=160)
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

    input_ids, pwds = build_prompt(tok, args.length, args.n_needles, args.prompt_seed)
    print(f'  prompt: {input_ids.shape[1]} tokens, passwords: {pwds}')

    print(f'\n=== BASELINE (dense SDPA) — {args.n_runs} runs of identical prompt ===')
    base_rows = run_n(model, tok, input_ids, pwds, n_runs=args.n_runs, max_new=args.max_new)
    for r in base_rows:
        print(f'  run {r["run"]:>2}: char_avg={r["char_avg"]:.3f}  strict={r["strict"]:.2f}  '
              f't={r["seconds"]:.1f}s  ans={r["answer"][:100]!r}')

    print(f'\n=== PATCHED (v5 trained, k_blocks={args.k_blocks}) — {args.n_runs} runs ===')
    originals = patch_all_v5(model, selectors,
                              block_size=args.block_size, k_blocks=args.k_blocks)
    try:
        # 1 warmup for FlexAttention compile
        _ = run_n(model, tok, input_ids, pwds, n_runs=1, max_new=args.max_new)
        patch_rows = run_n(model, tok, input_ids, pwds,
                           n_runs=args.n_runs, max_new=args.max_new)
    finally:
        restore(model, originals)
    for r in patch_rows:
        print(f'  run {r["run"]:>2}: char_avg={r["char_avg"]:.3f}  strict={r["strict"]:.2f}  '
              f't={r["seconds"]:.1f}s  ans={r["answer"][:100]!r}')

    print(f'\n=== STATISTICS ===')
    bs = stats(base_rows, 'char_avg')
    ps = stats(patch_rows, 'char_avg')
    print(f'  baseline char_avg: mean={bs["mean"]:.3f}  stdev={bs["stdev"]:.3f}  '
          f'range=[{bs["min"]:.3f},{bs["max"]:.3f}]  unique={bs["n_unique"]}')
    print(f'  patched  char_avg: mean={ps["mean"]:.3f}  stdev={ps["stdev"]:.3f}  '
          f'range=[{ps["min"]:.3f},{ps["max"]:.3f}]  unique={ps["n_unique"]}')

    bs_s = stats(base_rows, 'strict')
    ps_s = stats(patch_rows, 'strict')
    print(f'  baseline strict:   mean={bs_s["mean"]:.3f}  stdev={bs_s["stdev"]:.3f}  '
          f'range=[{bs_s["min"]:.3f},{bs_s["max"]:.3f}]')
    print(f'  patched  strict:   mean={ps_s["mean"]:.3f}  stdev={ps_s["stdev"]:.3f}  '
          f'range=[{ps_s["min"]:.3f},{ps_s["max"]:.3f}]')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model, 'length': args.length,
            'prompt_seed': args.prompt_seed, 'passwords': pwds,
            'n_runs': args.n_runs, 'k_blocks': args.k_blocks,
            'baseline_runs': base_rows,
            'patched_runs': patch_rows,
            'baseline_char_avg_stats': bs,
            'patched_char_avg_stats': ps,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
