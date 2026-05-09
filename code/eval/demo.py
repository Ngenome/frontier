'''Demo: see the trained-selector retrofit work.

End-to-end runnable script that:
  1. Loads Qwen2.5-7B-Instruct-1M.
  2. Builds a 4-needle multi-needle prompt at 96k tokens.
  3. Runs dense baseline → prints answer + time.
  4. Loads the 28 trained selectors and patches the model.
  5. Runs sparse → prints answer + time + speedup.

Use as a sanity check after the recovery (cycle 75) or as a reference for
how to integrate the patch into your own code.

Run:
  cd ~/frontier-research
  python code/eval/demo.py
'''
import os, sys, time, random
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
    return torch.cat([ctx, q], dim=1).cuda(), pwds, depths


def grade(answer, passwords):
    """Strict + lenient + char_avg, copied from regrade.py."""
    import re
    def strip_alnum(s):
        return re.sub(r'[^A-Z0-9]', '', s.upper())
    def char_overlap(a, p):
        target = strip_alnum(p)
        cand = strip_alnum(a)
        best = 0
        for start in range(len(cand) - len(target) + 1):
            match = sum(1 for i, c in enumerate(target) if start + i < len(cand) and cand[start + i] == c)
            best = max(best, match)
        return best / len(target)
    n = len(passwords)
    strict = sum(1 for p in passwords if p.upper() in answer.upper()) / n
    char_avg = sum(char_overlap(answer, p) for p in passwords) / n
    return strict, char_avg


def main():
    MODEL = 'Qwen/Qwen2.5-7B-Instruct-1M'
    SELECTORS = 'data/selector/all_layer_selectors_16k.pt'
    LENGTH = 98304
    K_BLOCKS = 4

    print(f'==> Loading {MODEL}')
    t0 = time.time()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()
    print(f'    loaded in {time.time()-t0:.1f}s, vram {torch.cuda.memory_allocated()/1e9:.1f} GB')

    print(f'==> Building 96k 4-needle prompt')
    input_ids, pwds, depths = make_prompt(tok, length=LENGTH)
    print(f'    {input_ids.shape[1]} tokens')
    print(f'    passwords: {pwds}')
    print(f'    depths:    {depths}')

    print(f'\n==> [1/2] Dense baseline (SDPA)')
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dense_time = time.time() - t0
    dense_ans = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)
    dense_strict, dense_char = grade(dense_ans, pwds)
    print(f'    {dense_time:.1f}s  strict={dense_strict:.2f}  char_avg={dense_char:.3f}')
    print(f'    {dense_ans[:140]!r}')

    print(f'\n==> Loading 28 trained selectors and patching')
    selectors = load_selectors(SELECTORS, device='cuda', dtype=torch.bfloat16,
                                nonlinearity='gelu')
    originals = patch_all_v5(model, selectors, block_size=128, k_blocks=K_BLOCKS)

    print(f'==> [2/2] Sparse + trained selectors (k_blocks={K_BLOCKS})')
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=160, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        sparse_time = time.time() - t0
        sparse_ans = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)
    finally:
        restore(model, originals)
    sparse_strict, sparse_char = grade(sparse_ans, pwds)
    print(f'    {sparse_time:.1f}s  strict={sparse_strict:.2f}  char_avg={sparse_char:.3f}')
    print(f'    {sparse_ans[:140]!r}')

    print(f'\n==> SUMMARY @ {LENGTH} tokens')
    print(f'    Dense  : {dense_time:5.1f}s   strict {dense_strict:.2f}   char_avg {dense_char:.3f}')
    print(f'    Sparse : {sparse_time:5.1f}s   strict {sparse_strict:.2f}   char_avg {sparse_char:.3f}')
    print(f'    Speedup: {dense_time/sparse_time:.2f}x   (single-iteration; no warmup)')
    print(f'    Quality delta (char_avg): {sparse_char - dense_char:+.3f}')
    print()
    print(f'    NOTE: This single-iteration speedup includes torch.compile dispatch.')
    print(f'    With warmup (bench_v5.py), e2e speedup at 96k is 1.80x.')
    print(f'    See papers/05-late-layer-sparse.md, Result 17 for the methodology.')
    print()
    print(f'    Sparse trained-selector retrofit on Qwen2.5-7B-Instruct-1M:')
    print(f'    320K trained params (0.005% of model), trained in 99 s on 80 examples.')


if __name__ == '__main__':
    main()
