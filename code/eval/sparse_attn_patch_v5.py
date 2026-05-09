'''v5: trained-selector block-sparse prefill.

Like v4 but block scoring uses a tiny per-layer trained selector instead
of head-0 Q*K block-mean x block-MAX. Selector weights live in a saved
state-dict at data/selector/all_layer_selectors_*.pt with structure:

    {'selectors': {layer_idx: state_dict, ...}, 'layers': [0, 1, ...]}

Each per-layer state_dict has 4 small linears (~11K params total):
    token_proj.{weight,bias}        Linear(head_dim -> 64)   # K input
    attn_score.{weight,bias}        Linear(64 -> 1)          # token salience
    token_to_summary.{weight,bias}  Linear(64 -> 16)         # K block embed
    q_proj.{weight,bias}            Linear(head_dim -> 16)   # Q block embed

Block score = q_emb @ k_emb.T (16-dim dot product). Top-k blocks per q-block
+ sink/recent. Falls back to SDPA at decode and short prefill (matches v4).

Reconstructed 2026-05-08 after the original /tmp/test_per_layer.py was
wiped on instance restart; cycle log entries 60-72 describe the design.
'''
import math, types, torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable
from transformers.models.qwen2.modeling_qwen2 import (
    apply_rotary_pos_emb, eager_attention_forward, ALL_ATTENTION_FUNCTIONS,
)
from torch.nn.attention.flex_attention import flex_attention as _flex, BlockMask

flex_attention = torch.compile(_flex, dynamic=False)


class BlockSelector(nn.Module):
    """Tiny attention-pool block summarizer + Q projection.

    Per K block: project tokens to 64-dim, score+softmax over block_size tokens,
    weighted-sum -> 64-dim summary, project to 16-dim k_emb.
    Per Q block: project each Q token to 16-dim, mean over block tokens -> q_emb.
    """
    def __init__(self, head_dim=128, hidden=64, embed=16, nonlinearity='gelu'):
        super().__init__()
        self.token_proj = nn.Linear(head_dim, hidden)
        self.attn_score = nn.Linear(hidden, 1)
        self.token_to_summary = nn.Linear(hidden, embed)
        self.q_proj = nn.Linear(head_dim, embed)
        self.nonlinearity = nonlinearity  # 'gelu' | 'relu' | 'none'

    @torch.no_grad()
    def k_embeds(self, k_tokens: torch.Tensor, block_size: int) -> torch.Tensor:
        """k_tokens: (full_seq, head_dim) -> k_emb: (n_kv_blocks, embed)."""
        n_kv = k_tokens.shape[0] // block_size
        k_blocks = k_tokens.reshape(n_kv, block_size, -1)               # (n_kv, bs, hd)
        h = self.token_proj(k_blocks)                                   # (n_kv, bs, hidden)
        if self.nonlinearity == 'gelu':
            h = F.gelu(h)
        elif self.nonlinearity == 'relu':
            h = F.relu(h)
        scores = self.attn_score(h).squeeze(-1)                         # (n_kv, bs)
        attn = scores.softmax(dim=-1)                                   # (n_kv, bs)
        summary = (attn.unsqueeze(-1) * h).sum(dim=1)                   # (n_kv, hidden)
        return self.token_to_summary(summary)                           # (n_kv, embed)

    @torch.no_grad()
    def q_embeds(self, q_tokens: torch.Tensor, block_size: int) -> torch.Tensor:
        """q_tokens: (n_q_blocks * bs, head_dim) -> q_emb: (n_q_blocks, embed)."""
        n_q = q_tokens.shape[0] // block_size
        q_blocks = q_tokens.reshape(n_q, block_size, -1)
        return self.q_proj(q_blocks).mean(dim=1)                        # (n_q, embed)

    @torch.no_grad()
    def block_scores(self, q_tokens, k_tokens, block_size):
        q_e = self.q_embeds(q_tokens, block_size)                       # (n_q, embed)
        k_e = self.k_embeds(k_tokens, block_size)                       # (n_kv, embed)
        return q_e @ k_e.t()                                            # (n_q, n_kv)


def load_selectors(path: str, device='cuda', dtype=torch.bfloat16,
                    nonlinearity='gelu') -> dict:
    """Load all_layer_selectors_*.pt -> {layer_idx: BlockSelector on device}.

    nonlinearity: 'gelu' | 'relu' | 'none'. The original training script was
    lost; the saved state-dict has only 4 linears (no nonlinearity weights),
    so we expose this as a knob and pick the variant that best reproduces
    the headline result.
    """
    blob = torch.load(path, map_location='cpu', weights_only=True)
    state_dicts = blob['selectors']
    sample = next(iter(state_dicts.values()))
    head_dim = sample['token_proj.weight'].shape[1]
    hidden = sample['token_proj.weight'].shape[0]
    embed = sample['token_to_summary.weight'].shape[0]
    out = {}
    for li, sd in state_dicts.items():
        sel = BlockSelector(head_dim=head_dim, hidden=hidden, embed=embed,
                            nonlinearity=nonlinearity)
        sel.load_state_dict(sd)
        sel.to(device=device, dtype=dtype).eval()
        for p in sel.parameters():
            p.requires_grad_(False)
        out[int(li)] = sel
    return out


def _causal_mask_mod(b, h, q, kv):
    return q >= kv


def _build_block_mask(scores, k_blocks, sink_blocks, recent_blocks,
                      n_q_blocks, n_kv_blocks, block_size, device):
    n_q, n_kv = n_q_blocks, n_kv_blocks
    causal = (torch.arange(n_kv, device=device).unsqueeze(0)
              <= torch.arange(n_q, device=device).unsqueeze(1))
    masked = scores.masked_fill(~causal, float('-inf'))
    topk_idx = masked.topk(min(k_blocks, n_kv), dim=-1).indices
    is_sel = torch.zeros(n_q, n_kv, dtype=torch.bool, device=device)
    is_sel.scatter_(-1, topk_idx, True)
    if sink_blocks > 0:
        is_sel[:, :sink_blocks] |= causal[:, :sink_blocks]
    if recent_blocks > 0:
        for q_b in range(n_q):
            lo = max(0, q_b - recent_blocks + 1)
            is_sel[q_b, lo:q_b + 1] = True
    counts = is_sel.sum(dim=-1)
    max_blocks = int(counts.max().item())
    positions = torch.arange(n_kv, device=device, dtype=torch.int32).unsqueeze(0).expand(n_q, n_kv)
    sentinel = positions.masked_fill(~is_sel, n_kv)
    kv_indices = sentinel.sort(dim=-1, stable=True).values[:, :max_blocks].contiguous()
    kv_num_blocks = counts.to(torch.int32).reshape(1, 1, n_q)
    kv_indices = kv_indices.reshape(1, 1, n_q, max_blocks)
    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=_causal_mask_mod,
        seq_lengths=(n_q * block_size, n_kv * block_size),
        compute_q_blocks=False,
    )


def make_patched_forward_v5(layer_idx, selector: BlockSelector, original_forward,
                             block_size=128, k_blocks=16,
                             sink_blocks=4, recent_blocks=4, min_seq=8192):
    def patched_forward(self, hidden_states, position_embeddings, attention_mask,
                        past_key_values=None, cache_position=None, **kwargs):
        # Fast path (cycle 90): on decode (q_len=1) or short prefill, defer to
        # the unmodified original forward. Avoids the ~13 ms/token overhead
        # cycle 89 measured from the patched_forward Python wrapper.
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
            # Partial prefill with cache present (chunk-prefill) — block-mask
            # requires n_q == n_kv. Fall back to dense.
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

        # Trained selector block scoring (head-0 Q, head-0 K pre-replication).
        with torch.no_grad():
            q_h = q[0, 0, :, :]                                  # (padded_seq, head_dim)
            k_h = k[0, 0, :, :]                                  # (padded_seq, head_dim)
            block_scores = selector.block_scores(q_h, k_h, bs)   # (n_q, n_kv)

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


def patch_all_v5(model, selectors: dict, **kwargs):
    """selectors: {layer_idx: BlockSelector}. Patches every layer that has one."""
    originals = {}
    for li, layer in enumerate(model.model.layers):
        if li not in selectors:
            continue
        a = layer.self_attn
        original_forward = a.forward
        originals[li] = original_forward
        a.forward = types.MethodType(
            make_patched_forward_v5(li, selectors[li], original_forward, **kwargs), a)
    return originals


def restore(model, originals):
    for li, fwd in originals.items():
        model.model.layers[li].self_attn.forward = fwd


# --- Mistral variant (same selector arch, different attention module imports) ---
def make_patched_forward_v5_mistral(layer_idx, selector: BlockSelector, original_forward,
                                     block_size=128, k_blocks=16,
                                     sink_blocks=4, recent_blocks=4, min_seq=8192):
    from transformers.models.mistral.modeling_mistral import (
        apply_rotary_pos_emb as mistral_apply_rope,
        eager_attention_forward as mistral_eager,
        ALL_ATTENTION_FUNCTIONS as mistral_attn_funcs,
    )

    def patched_forward(self, hidden_states, position_embeddings, attention_mask,
                        past_key_values=None, cache_position=None, **kwargs):
        # Fast path (cycle 90): defer decode/short-prefill to the unmodified original.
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
        q, k = mistral_apply_rope(q, k, cos, sin)
        if past_key_values is not None:
            ck = {'sin': sin, 'cos': cos, 'cache_position': cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, ck)

        q_len, full_seq = q.shape[-2], k.shape[-2]
        if q_len != full_seq:
            ai: Callable = mistral_attn_funcs.get_interface(
                self.config._attn_implementation, mistral_eager)
            out, w = ai(self, q, k, v, attention_mask, dropout=0.0,
                        scaling=self.scaling, sliding_window=getattr(self, 'sliding_window', None),
                        **kwargs)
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


def patch_all_v5_mistral(model, selectors: dict, **kwargs):
    originals = {}
    for li, layer in enumerate(model.model.layers):
        if li not in selectors:
            continue
        a = layer.self_attn
        original_forward = a.forward
        originals[li] = original_forward
        a.forward = types.MethodType(
            make_patched_forward_v5_mistral(li, selectors[li], original_forward, **kwargs), a)
    return originals
