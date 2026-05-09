'''Test the cycle-90 deployment pattern: patch-for-prefill, restore-for-decode.

Cycle 89 found: patched decode is 0.74x baseline because the patched_forward
wrapper has overhead (cycle 90 found the overhead is in transformers' dispatch
chain, not in patched_forward itself; fast-path inside patched_forward didn't
help).

Application-side fix: install the patch ONLY for prefill, then restore() and
let HF do dense decode normally.

Compares three configurations:
  A. Standard:  patch -> generate(max_new_tokens=N) -> restore
  B. Split:     patch -> generate(max_new_tokens=1) -> restore -> generate(...)
  C. Baseline:  no patch -> generate(max_new_tokens=N)

If B is meaningfully faster than A, the cycle-90 hypothesis holds.
'''
import argparse, time, os, sys, random
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import build_multi_context, QUESTION_MULTI


def make_prompt(tok, length=98304, n_needles=4, seed=0):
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
def run_standard(model, tok, input_ids, selectors, max_new):
    """Patch -> generate -> restore."""
    originals = patch_all_v5(model, selectors, block_size=128, k_blocks=4)
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        dt = time.time() - t0
    finally:
        restore(model, originals)
    ans = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)
    return dt, ans


@torch.no_grad()
def run_split(model, tok, input_ids, selectors, max_new):
    """Patch -> generate(1 token) -> restore -> generate(rest)."""
    originals = patch_all_v5(model, selectors, block_size=128, k_blocks=4)
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        # Sparse prefill: generate exactly 1 token (forces full prefill + 1 decode step)
        out1 = model.generate(input_ids, max_new_tokens=1, do_sample=False,
                              pad_token_id=tok.eos_token_id,
                              return_dict_in_generate=True, use_cache=True)
        kv = out1.past_key_values
        seq1 = out1.sequences  # input_ids + 1 generated token
    finally:
        # Restore BEFORE the rest of the decode
        restore(model, originals)
    # Continue with dense decode
    out2 = model.generate(seq1, past_key_values=kv,
                          max_new_tokens=max_new - 1, do_sample=False,
                          pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.time() - t0
    ans = tok.decode(out2[0][input_ids.shape[1]:], skip_special_tokens=True)
    return dt, ans


@torch.no_grad()
def run_baseline(model, tok, input_ids, max_new):
    """No patch — pure dense baseline."""
    torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.time() - t0
    ans = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)
    return dt, ans


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--max-new', type=int, default=64)
    p.add_argument('--prompt-seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--iters', type=int, default=2)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f'Loading Qwen2.5-7B-Instruct-1M...')
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct-1M')
    model = AutoModelForCausalLM.from_pretrained(
        'Qwen/Qwen2.5-7B-Instruct-1M',
        torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()
    print(f'  vram {torch.cuda.memory_allocated()/1e9:.1f} GB')

    selectors = load_selectors('data/selector/all_layer_selectors_16k.pt',
                                device='cuda', dtype=torch.bfloat16,
                                nonlinearity='gelu')
    input_ids, pwds = make_prompt(tok, length=args.length, seed=args.prompt_seed)
    print(f'  prompt: {input_ids.shape[1]} tokens, passwords: {pwds}')
    print(f'  max_new={args.max_new}, warmup={args.warmup}, iters={args.iters}')

    # Warmup each pattern
    print(f'\n  warming up...')
    for _ in range(args.warmup):
        run_baseline(model, tok, input_ids, args.max_new)
        run_standard(model, tok, input_ids, selectors, args.max_new)
        try:
            run_split(model, tok, input_ids, selectors, args.max_new)
        except Exception as e:
            print(f'  SPLIT pattern failed during warmup: {type(e).__name__}: {e}')
            print(f'  Falling back to standard-only comparison')
            args._split_broken = True

    # Timed iterations
    print(f'\n=== Timing ({args.iters} iterations each) ===')
    base_times, std_times, split_times = [], [], []
    for i in range(args.iters):
        bt, ba = run_baseline(model, tok, input_ids, args.max_new)
        base_times.append(bt)
        st, sa = run_standard(model, tok, input_ids, selectors, args.max_new)
        std_times.append(st)
        if not getattr(args, '_split_broken', False):
            try:
                spt, spa = run_split(model, tok, input_ids, selectors, args.max_new)
                split_times.append(spt)
            except Exception as e:
                print(f'  iter {i}: split failed: {e}')

    def med(xs): return sorted(xs)[len(xs)//2] if xs else float('nan')
    bm, sm, spm = med(base_times), med(std_times), med(split_times)
    print(f'\n  Baseline (dense, no patch): {bm:.2f}s  (times: {base_times})')
    print(f'  Standard (patch+gen+restore):{sm:.2f}s  speedup={bm/sm:.2f}x')
    if split_times:
        print(f'  Split (sparse prefill + dense decode): {spm:.2f}s  speedup={bm/spm:.2f}x')
        print(f'  Split vs Standard improvement: {sm/spm:.2f}x  ({sm-spm:+.2f}s saved)')
    # Show last answer to verify correctness
    if split_times:
        print(f'\n  Last split answer: {spa[:140]!r}')


if __name__ == '__main__':
    main()
