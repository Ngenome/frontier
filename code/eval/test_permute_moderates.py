'''Permutation test for the regularizer hypothesis (cycle 105/107 follow-up).

Cycle 104 found: moderate retrievers act as attention regularizers, not
content matchers. Cycle 107: cheap content-blind selection (v4) fails
because it loses the strong-retriever signal. Open question: at moderate
retrievers, are the trained selectors interchangeable across layers?

Test: keep trained selectors at strong retrievers (recall >= 0.85),
PERMUTE the trained selectors among moderate retrievers (recall 0.55-0.85),
skip weak retrievers (recall < 0.55). Run multi-needle at 96k.

If quality stays at ~0.93 char_avg (matching cycle 78 baseline of trained-
all-28), regularizers are interchangeable. If quality drops, each
moderate selector learned layer-specific content.
'''
import argparse, json, random, time, os, sys
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore
from multineedle import run_one as run_multineedle


# From cycle 95 mean recall data:
STRONG = {4, 7, 9, 13, 14, 21, 22, 25, 27}              # mean recall >= 0.85
MODERATE = {2, 5, 6, 8, 10, 11, 12, 16, 17, 18, 20, 23, 26}  # 0.55 - 0.85
WEAK = {0, 1, 3, 15, 19, 24}                            # < 0.55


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
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--max-new', type=int, default=160)
    p.add_argument('--permute-seed', type=int, default=42)
    p.add_argument('--permute-tier', default='moderate',
                   choices=['moderate', 'strong'],
                   help='which tier to permute selectors among')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct-1M')
    model = AutoModelForCausalLM.from_pretrained(
        'Qwen/Qwen2.5-7B-Instruct-1M', torch_dtype=torch.bfloat16,
        device_map='cuda', attn_implementation='sdpa')
    model.eval()

    sels_full = load_selectors('data/selector/all_layer_selectors_16k.pt',
                                device='cuda', dtype=torch.bfloat16, nonlinearity='gelu')

    # Build permuted selector dict for the chosen tier
    tier_layers = sorted(MODERATE if args.permute_tier == 'moderate' else STRONG)
    rng = random.Random(args.permute_seed)
    permuted_targets = tier_layers[:]
    rng.shuffle(permuted_targets)
    while any(a == b for a, b in zip(tier_layers, permuted_targets)):
        rng.shuffle(permuted_targets)
    perm_map = dict(zip(tier_layers, permuted_targets))
    print(f'Permutation tier: {args.permute_tier}')
    print(f'Permutation ({args.permute_tier} layer -> selector trained at layer):')
    for src, dst in perm_map.items():
        print(f'  layer {src} <- selector from layer {dst}')

    # Configurations to test
    trials = [gen_trial(s) for s in range(args.seeds)]

    def run_config(name, build_sels):
        sels = build_sels()
        rows = []
        print(f'\n=== {name} ===')
        for s, (pwds, depths) in enumerate(trials):
            torch.cuda.reset_peak_memory_stats()
            r_b = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
            originals = patch_all_v5(model, sels, block_size=128, k_blocks=args.k_blocks)
            try:
                r_p = run_multineedle(model, tok, args.length, depths, pwds, max_new=args.max_new)
            finally:
                restore(model, originals)
            print(f'  seed {s}: base={r_b["recall"]:.2f} patched={r_p["recall"]:.2f} t={r_p["seconds"]:.1f}s')
            rows.append({'seed': s, 'baseline': r_b, 'patched': r_p})
        avg_b = sum(r['baseline']['recall'] for r in rows) / len(rows)
        avg_p = sum(r['patched']['recall'] for r in rows) / len(rows)
        print(f'  Avg: base={avg_b:.3f}  patched={avg_p:.3f}')
        return rows, avg_b, avg_p

    # Configuration A: original — all 28 trained selectors at their original layers
    rows_orig, b_orig, p_orig = run_config(
        'A. Original (all 28 trained at original layers)',
        lambda: dict(sels_full))

    # Configuration B: permuted selectors at the chosen tier
    def build_permuted():
        out = {}
        # All non-tier layers get their original selector
        for li in (STRONG | MODERATE):
            if li not in tier_layers:
                out[li] = sels_full[li]
        # Tier layers: permuted
        for li in tier_layers:
            out[li] = sels_full[perm_map[li]]
        return out
    rows_perm, b_perm, p_perm = run_config(
        f'B. Permuted {args.permute_tier} selectors (others: original; weak: dense)',
        build_permuted)

    # Configuration C: trained at strong only (cycle 104 baseline for comparison)
    def build_strong_only():
        return {li: sels_full[li] for li in STRONG}
    rows_strong, b_strong, p_strong = run_config(
        'C. Trained at strong only (moderates+weak dense)',
        build_strong_only)

    print(f'\n=== SUMMARY ===')
    print(f'  A. Original 28 trained:           patched {p_orig:.3f}')
    print(f'  B. Permuted moderates (9 strong + 13 perm + 6 dense):')
    print(f'     patched {p_perm:.3f}')
    print(f'  C. Strong only (9 strong + 19 dense, no moderates):')
    print(f'     patched {p_strong:.3f}')

    if args.out:
        Path(args.out).write_text(json.dumps({
            'permutation': {str(k): v for k, v in perm_map.items()},
            'A_original': {'rows': rows_orig, 'patched_avg': p_orig, 'baseline_avg': b_orig},
            'B_permuted': {'rows': rows_perm, 'patched_avg': p_perm, 'baseline_avg': b_perm},
            'C_strong_only': {'rows': rows_strong, 'patched_avg': p_strong, 'baseline_avg': b_strong},
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
