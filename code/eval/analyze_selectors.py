'''Inspect trained selector weights — what do they learn?

Per layer the selector has 4 linears (~11K params):
  token_proj       Linear(head_dim=128 -> hidden=64)   K token projection
  attn_score       Linear(64 -> 1)                     per-token attention score
  token_to_summary Linear(64 -> 16)                    K block embedding
  q_proj           Linear(128 -> 16)                   Q block embedding

Block score = q_emb dot k_emb. So q_proj and token_to_summary map into
a shared 16-dim space. Their singular structure tells us what the model
is comparing in that space.

Hypotheses checked:
  H1: per-layer norms reflect cycle 18-21 boundary (layers 0-22 "doing
      more", 23-27 "doing less" since cheap selectors suffice there)
  H2: q_proj and token_to_summary are roughly aligned in singular bases —
      i.e. the 16-dim embedding has a real shared geometry
  H3: attn_score is highly directional — selects on a few feature axes
'''
import argparse, json, sys
from pathlib import Path
import torch

def stat(t):
    return {
        'shape': tuple(t.shape),
        'frob': float(t.norm().item()),
        'max_abs': float(t.abs().max().item()),
        'sv': [float(s.item()) for s in torch.linalg.svdvals(t)[:4]],
    }


def cos(a, b):
    a = a.flatten(); b = b.flatten()
    return float((a @ b / (a.norm() * b.norm() + 1e-9)).item())


def analyze(path):
    blob = torch.load(path, map_location='cpu', weights_only=True)
    sels = blob['selectors']
    layers = blob['layers']
    n_layers = len(layers)

    print(f'\n=== {path}  ({n_layers} layers) ===')

    # H1: per-layer Frobenius norm of token_proj (the "biggest" matrix)
    print('\n[H1] Per-layer Frobenius norms (looking for cycle 18-21 boundary at layer 22):')
    print(f'  {"layer":>5} {"token_proj":>11} {"attn_score":>11} {"tok_to_sum":>11} {"q_proj":>11}')
    norms = []
    for li in layers:
        sd = sels[li]
        n = (sd['token_proj.weight'].norm().item(),
             sd['attn_score.weight'].norm().item(),
             sd['token_to_summary.weight'].norm().item(),
             sd['q_proj.weight'].norm().item())
        norms.append((li, n))
        marker = ' <-- boundary' if li == 22 else ''
        print(f'  {li:>5} {n[0]:>11.3f} {n[1]:>11.3f} {n[2]:>11.3f} {n[3]:>11.3f}{marker}')

    # Group means
    early = [n for li, n in norms if li <= 22]
    late = [n for li, n in norms if li > 22]
    if late:
        print(f'\n  Mean norms layers 0-22 ({len(early)} layers):')
        for k, name in enumerate(['token_proj', 'attn_score', 'token_to_summary', 'q_proj']):
            m = sum(n[k] for n in early) / len(early)
            print(f'    {name}: {m:.3f}')
        print(f'  Mean norms layers 23-{layers[-1]} ({len(late)} layers):')
        for k, name in enumerate(['token_proj', 'attn_score', 'token_to_summary', 'q_proj']):
            m = sum(n[k] for n in late) / len(late)
            print(f'    {name}: {m:.3f}')

    # H2: alignment of q_proj and token_to_summary as maps into 16-dim space
    print('\n[H2] q_proj vs token_to_summary alignment:')
    print('     (cosine of left-singular-vectors — i.e. what they "see" from inputs)')
    print('     q_proj acts on Q (128-dim head_dim); token_to_summary acts on hidden (64-dim).')
    print('     They live in different input spaces, so direct cosine of weights is meaningless.')
    print('     Instead: top right-singular-vectors are how each maps to 16-dim output.')
    print(f'  {"layer":>5} {"q top-sv":>16} {"t2s top-sv":>16} {"out cos":>10}')
    for li in [0, 6, 12, 18, 22, 23, 27] if 27 in layers else layers[::4]:
        if li not in sels: continue
        sd = sels[li]
        q_w = sd['q_proj.weight']            # (16, 128)
        t_w = sd['token_to_summary.weight']  # (16, 64)
        # Right singular vectors (output space) of each
        u_q, s_q, v_q = torch.linalg.svd(q_w, full_matrices=False)
        u_t, s_t, v_t = torch.linalg.svd(t_w, full_matrices=False)
        # Top-1 left singular vector = principal direction in 16-dim output
        top_q = u_q[:, 0]   # (16,)
        top_t = u_t[:, 0]   # (16,)
        # Cosine in 16-dim output space
        c = float((top_q @ top_t / (top_q.norm() * top_t.norm() + 1e-9)).item())
        print(f'  {li:>5}  q-svals: {s_q[:3].tolist()}  t-svals: {s_t[:3].tolist()}  align={c:+.3f}')

    # H3: attn_score directionality — what 64-dim direction does it pick out?
    print('\n[H3] attn_score weight directionality (sparsity of which 64-dim feature it weights):')
    print(f'  {"layer":>5} {"frob":>8} {"max/frob":>9} {"top3 abs":>30}')
    for li in [0, 6, 12, 18, 22, 23, 27] if 27 in layers else layers[::4]:
        if li not in sels: continue
        w = sels[li]['attn_score.weight'].squeeze(0)  # (64,)
        top = w.abs().topk(3).values.tolist()
        ratio = w.abs().max().item() / w.norm().item()
        print(f'  {li:>5}  {w.norm().item():>8.3f}  {ratio:>9.3f}  {[f"{x:.3f}" for x in top]}')

    # Cross-layer similarity of each weight (just first vs last)
    print('\n[Cross-layer] first-vs-middle-vs-last selector cosine:')
    if len(layers) >= 3:
        l0, lm, le = layers[0], layers[len(layers)//2], layers[-1]
        for k in ['token_proj.weight', 'attn_score.weight', 'token_to_summary.weight', 'q_proj.weight']:
            c0_m = cos(sels[l0][k], sels[lm][k])
            c0_e = cos(sels[l0][k], sels[le][k])
            cm_e = cos(sels[lm][k], sels[le][k])
            print(f'  {k:>30}: cos(0,{lm})={c0_m:+.3f}  cos(0,{le})={c0_e:+.3f}  cos({lm},{le})={cm_e:+.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('paths', nargs='+', help='paths to *_selectors.pt files')
    args = p.parse_args()
    for path in args.paths:
        analyze(path)


if __name__ == '__main__':
    main()
