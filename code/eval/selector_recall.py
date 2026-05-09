'''Per-layer trained-selector recall@k on multi-needle.

Builds a multi-needle prompt with known needle token positions. Patches the
model with v5 + a hook that captures per-layer block_scores at the LAST
q-block (the question region). Computes:

  - which kv-blocks contain a needle
  - selector's top-k kv-blocks per layer
  - recall@k per layer (fraction of needles in the top-k)

Tells us whether trained selectors really learn to point at needles, or
something else.
'''
import argparse, json, time, os, sys, random
from pathlib import Path
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sparse_attn_patch_v5 import (
    load_selectors, BlockSelector, _build_block_mask, flex_attention,
)
from multineedle import build_multi_context, NEEDLE_FMT, QUESTION_MULTI

# Captured per-forward: list of (layer_idx, scores_at_last_q_block_tensor)
_CAPTURE = []


def make_capturing_patched_forward(layer_idx, selector, original_forward,
                                   block_size=128, k_blocks=4,
                                   sink_blocks=4, recent_blocks=4, min_seq=8192):
    """Like make_patched_forward_v5 but also captures the selector's last-q-block scores."""
    import torch.nn.functional as F
    import types
    from transformers.models.qwen2.modeling_qwen2 import (
        apply_rotary_pos_emb, eager_attention_forward, ALL_ATTENTION_FUNCTIONS,
    )
    from typing import Callable

    def patched_forward(self, hidden_states, position_embeddings, attention_mask,
                        past_key_values=None, cache_position=None, **kwargs):
        if hidden_states.shape[1] < min_seq:
            return original_forward(hidden_states, position_embeddings, attention_mask,
                                    past_key_values=past_key_values,
                                    cache_position=cache_position, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            ck = {'sin': sin, 'cos': cos, 'cache_position': cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, ck)

        q_len, full_seq = q.shape[-2], k.shape[-2]
        if q_len != full_seq:
            ai: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward)
            out, w = ai(self, q, k, v, attention_mask, dropout=0.0,
                        scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
            out = out.reshape(*input_shape, -1).contiguous()
            return self.o_proj(out), w

        bs = block_size
        pad = (bs - q_len % bs) % bs
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
        padded_seq = q.shape[-2]
        n_q = padded_seq // bs
        n_kv = padded_seq // bs

        num_q_h, num_kv_h = q.shape[1], k.shape[1]
        if num_q_h != num_kv_h:
            k_full = k.repeat_interleave(num_q_h // num_kv_h, dim=1)
            v_full = v.repeat_interleave(num_q_h // num_kv_h, dim=1)
        else:
            k_full = k; v_full = v

        with torch.no_grad():
            q_h = q[0, 0, :, :]
            k_h = k[0, 0, :, :]
            block_scores = selector.block_scores(q_h, k_h, bs)
            # Capture scores at last (real, not padded) q-block
            n_real_q_blocks = (q_len + bs - 1) // bs
            last_q_idx = n_real_q_blocks - 1
            _CAPTURE.append({
                'layer': layer_idx,
                'last_q_block': last_q_idx,
                'n_kv_blocks': n_kv,
                'scores': block_scores[last_q_idx].cpu().clone(),
            })

        bm = _build_block_mask(block_scores, k_blocks=k_blocks,
                               sink_blocks=sink_blocks, recent_blocks=recent_blocks,
                               n_q_blocks=n_q, n_kv_blocks=n_kv,
                               block_size=bs, device=q.device)

        out = flex_attention(q, k_full, v_full, block_mask=bm)
        if pad:
            out = out[:, :, :q_len, :]
        out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out), None

    return patched_forward


def patch_with_capture(model, selectors, **kwargs):
    import types
    originals = {}
    for li, layer in enumerate(model.model.layers):
        if li not in selectors:
            continue
        a = layer.self_attn
        original_forward = a.forward
        originals[li] = original_forward
        a.forward = types.MethodType(
            make_capturing_patched_forward(li, selectors[li], original_forward, **kwargs), a)
    return originals


def restore(model, originals):
    for li, fwd in originals.items():
        model.model.layers[li].self_attn.forward = fwd


def find_needle_blocks(input_ids_tensor, needle_token_ids_list, block_size=128):
    """For each needle (a list of token ids), find which block(s) it lies in.

    Returns: list of sets, one per needle, of kv-block indices the needle overlaps."""
    ids = input_ids_tensor[0].tolist()
    n_tokens = len(ids)
    n_blocks = (n_tokens + block_size - 1) // block_size

    out = []
    for needle_ids in needle_token_ids_list:
        # Find subsequence
        nl = len(needle_ids)
        positions = []
        for i in range(n_tokens - nl + 1):
            if ids[i:i+nl] == needle_ids:
                positions.append(i)
        if not positions:
            out.append(set())
            continue
        # Just use first occurrence
        p = positions[0]
        # Block(s) the needle spans
        b_start = p // block_size
        b_end = (p + nl - 1) // block_size
        out.append(set(range(b_start, b_end + 1)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct-1M')
    p.add_argument('--selectors', default='data/selector/all_layer_selectors_16k.pt')
    p.add_argument('--length', type=int, default=98304)
    p.add_argument('--prompt-seed', type=int, default=0)
    p.add_argument('--n-needles', type=int, default=4)
    p.add_argument('--k-blocks', type=int, default=4)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--sink-blocks', type=int, default=4)
    p.add_argument('--recent-blocks', type=int, default=4)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f'loading {args.model}...')
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa',
    )
    model.eval()
    print(f'  vram: {torch.cuda.memory_allocated()/1e9:.2f} GB')

    selectors = load_selectors(args.selectors, device='cuda', dtype=torch.bfloat16,
                               nonlinearity='gelu')

    # Build prompt with multineedle's exact gen_trial logic
    rnd = random.Random(args.prompt_seed * 13 + 7)
    pwds = [
        '-'.join(''.join(rnd.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                 for _ in range(2))
        for _ in range(args.n_needles)
    ]
    depths = [round((i + 1) / (args.n_needles + 1) + rnd.uniform(-0.04, 0.04), 2)
              for i in range(args.n_needles)]
    depths = [max(0.05, min(0.95, d)) for d in depths]
    print(f'  passwords: {pwds}')
    print(f'  depths:    {depths}')

    ctx = build_multi_context(args.length, depths, pwds, tok, args.prompt_seed)
    q = tok(QUESTION_MULTI, add_special_tokens=False, return_tensors='pt').input_ids
    input_ids = torch.cat([ctx, q], dim=1).cuda()
    print(f'  prompt: {input_ids.shape[1]} tokens')

    # Build needle token id sequences (one per needle)
    needle_ids_list = []
    for i, pwd in enumerate(pwds, 1):
        text = NEEDLE_FMT.format(idx=i, pwd=pwd)
        needle_ids_list.append(tok(text, add_special_tokens=False).input_ids)

    needle_blocks_per_needle = find_needle_blocks(input_ids.cpu(), needle_ids_list,
                                                   block_size=args.block_size)
    all_needle_blocks = set()
    for s in needle_blocks_per_needle:
        all_needle_blocks |= s
    print(f'  needle kv-blocks (per needle): {[sorted(s) for s in needle_blocks_per_needle]}')
    print(f'  union of needle blocks: {sorted(all_needle_blocks)}')

    # Patch + run forward
    _CAPTURE.clear()
    originals = patch_with_capture(model, selectors,
                                    block_size=args.block_size,
                                    k_blocks=args.k_blocks,
                                    sink_blocks=args.sink_blocks,
                                    recent_blocks=args.recent_blocks)
    try:
        with torch.no_grad():
            _ = model(input_ids, use_cache=False)
    finally:
        restore(model, originals)

    print(f'\n=== captured {len(_CAPTURE)} layers ===')
    rows = []
    for cap in _CAPTURE:
        scores = cap['scores']  # (n_kv,)
        # top-k content blocks
        topk = scores.topk(args.k_blocks).indices.tolist()
        topk_set = set(topk)

        # Selector's "view": top-k content + sink (0..sink-1) + recent (n_kv-recent..n_kv-1)
        # But only the content top-k is what the SELECTOR actively chose.
        # For analysis, we look at top-k content recall.
        per_needle_recall = [
            int(bool(topk_set & needle_set)) for needle_set in needle_blocks_per_needle
        ]
        recall = sum(per_needle_recall) / len(needle_blocks_per_needle)

        # Top-k including sink+recent (the actual attended blocks)
        sink = set(range(args.sink_blocks))
        recent = set(range(cap['n_kv_blocks'] - args.recent_blocks, cap['n_kv_blocks']))
        attended = topk_set | sink | recent
        per_needle_attended = [
            int(bool(attended & needle_set)) for needle_set in needle_blocks_per_needle
        ]
        attended_recall = sum(per_needle_attended) / len(needle_blocks_per_needle)

        rows.append({'layer': cap['layer'], 'topk': topk,
                     'topk_recall': recall,
                     'attended_recall': attended_recall,
                     'per_needle_in_topk': per_needle_recall,
                     'per_needle_attended': per_needle_attended})

    # Print summary
    print(f'\n{"layer":>5} {"top-k content blocks":>30} {"recall@k":>10} {"attended_recall":>16}')
    for r in rows:
        print(f'  {r["layer"]:>3} {str(r["topk"]):>30} {r["topk_recall"]:>10.2f} {r["attended_recall"]:>16.2f}')

    avg_topk = sum(r['topk_recall'] for r in rows) / len(rows)
    avg_att = sum(r['attended_recall'] for r in rows) / len(rows)
    print(f'\n  AVG topk_recall: {avg_topk:.3f}  (selector content-only)')
    print(f'  AVG attended_recall: {avg_att:.3f}  (with sink+recent)')

    # Per-needle: how many layers picked each needle
    per_needle_layer_count = [0] * args.n_needles
    for r in rows:
        for i, hit in enumerate(r['per_needle_in_topk']):
            per_needle_layer_count[i] += hit
    print(f'\n  Per-needle: how many of 28 layers had it in top-{args.k_blocks}:')
    for i, (pwd, cnt) in enumerate(zip(pwds, per_needle_layer_count), 1):
        print(f'    needle #{i} ({pwd}): {cnt}/28 layers')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'model': args.model, 'length': args.length,
            'passwords': pwds, 'depths': depths,
            'k_blocks': args.k_blocks, 'block_size': args.block_size,
            'needle_blocks_per_needle': [sorted(list(s)) for s in needle_blocks_per_needle],
            'rows': rows,
            'avg_topk_recall': avg_topk,
            'avg_attended_recall': avg_att,
        }, indent=2))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
