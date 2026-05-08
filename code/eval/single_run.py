'''Single fixed-prompt greedy run — for cross-session bf16 variance test.

Loads model, runs ONE greedy forward on a fixed prompt, prints char_avg + answer.
Each invocation is a fresh process (fresh CUDA init, fresh memory state).
'''
import argparse, sys, os, random, json
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import build_multi_context, QUESTION_MULTI
from regrade import grade_row


def make_password(seed):
    rnd = random.Random(seed)
    return '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    for _ in range(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--mode', choices=['baseline', 'patched'], required=True)
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--prompt-seed', type=int, default=1)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--out-jsonl', required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()

    # Match gen_trial in test_v5_multineedle.py exactly:
    rnd = random.Random(args.prompt_seed * 13 + 7)
    pwds = [
        '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                 for _ in range(2))
        for _ in range(args.n_needles)
    ]
    depths_template = [round((i + 1) / (args.n_needles + 1), 2) for i in range(args.n_needles)]
    depths = [round(d + rnd.uniform(-0.04, 0.04), 2) for d in depths_template]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    ctx = build_multi_context(args.length, depths, pwds, tok, args.prompt_seed)
    q = tok(QUESTION_MULTI, add_special_tokens=False, return_tensors='pt').input_ids
    input_ids = torch.cat([ctx, q], dim=1).cuda()

    if args.mode == 'patched':
        sels = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16,
                              nonlinearity='gelu')
        originals = patch_all_v5(model, sels, block_size=128, k_blocks=args.k_blocks)

    with torch.no_grad():
        out_ids = model.generate(input_ids, max_new_tokens=args.max_new,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
    ans = tok.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
    s, l, c = grade_row(pwds, ans)

    rec = {'mode': args.mode, 'k_blocks': args.k_blocks if args.mode == 'patched' else None,
           'strict': s, 'lenient': l, 'char_avg': c, 'answer': ans[:200],
           'passwords': pwds}
    with open(args.out_jsonl, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(f'{args.mode}: char_avg={c:.4f} strict={s:.2f} ans={ans[:120]!r}')


if __name__ == '__main__':
    main()
