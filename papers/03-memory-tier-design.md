# Memory-Tier Design v0 — Sub-Quadratic Block Selection on Qwen2.5

Date: 2026-05-06 · Targets: Qwen2.5-1.5B-Instruct (28 layers, 12 query heads, 2 KV heads, head_dim 128)

## Problem
Qwen2.5-1.5B has perfect needle accuracy at 16k but **drops to 0/2 at 32k depth 0.1, 1/2 at depth 0.3** (cycle 5 data). The model has the information in its KV cache at 32k — softmax is just diluting attention away from the needle. Adding more compute or longer training won't fix dilution; better *focus* will.

## Hypothesis
For each query, only a small subset of past tokens carry signal. If we pre-select those tokens via a cheap routing step, then attend densely within the selection, we get:
- Lower attention dilution → better recall at long context.
- Sub-quadratic cost (with a real sparse kernel) → better scaling.

This is the SubQ/SSA insight, restricted to a *training-free retrofit* on an existing instruct model.

## Mechanism — block-mean top-k selection

For each attention layer we patch:

1. **Block the KV stream.** Chunk K, V into contiguous blocks of `B = 256` tokens. Number of blocks `nB = seq_len / B`.
2. **Block summary.** Compute `K_block_mean[b] = mean(K[b*B : (b+1)*B], dim=seq)` — one summary vector per block per head.
3. **Per-query scoring.** For each query token `q`, score every block: `s[q, b] = q · K_block_mean[b]`.
4. **Top-k selection.** Keep top `k = 8` blocks per query. Always also include: the first 4 blocks (attention-sink) and last 4 blocks (recent locality), masked-or'd into the selection.
5. **Restricted attention.** Compute attention mask that allows only selected-block tokens. Run standard SDPA with that mask.

## Cost
- Block summary: O(n · d) per layer.
- Scoring: O(n · nB · d) = O(n · n/B · d) = O(n² · d / B). With B=256, this is 256× less than full attention. Still asymptotically n² in the v0 implementation — that's the *practical compromise* for the MVP. **A real subquadratic version requires building an HNSW/IVF/LSH index on `K_block_mean` and querying it in O(log nB) per query** — defer to v1.
- Restricted attention: O(n · k·B · d). Constant `k·B = 2048` so this is linear in n.

So v0 attention has the linear restricted-attention cost AND a 256× reduced quadratic scoring cost. Real wall-clock speedup at long context but not asymptotic. v1 is where we get true sub-quadratic.

## Why this MAY recover dilution failures
At 32k tokens, Qwen-1.5B has 32768 keys per query. The softmax distributes attention across all of them; the needle's score gets buried under thousands of moderate-relevance fillers. Block selection forces the model to commit to a small set BEFORE softmax — the needle either wins block selection (large score → in top-k → recoverable) or it doesn't (and we know to iterate on the routing).

If the needle is at depth 0.1 (early), the attention-sink-always-on first-4-blocks rule keeps it in scope. If at depth 0.5, the routing has to find it. That's the test.

## Where in the model to insert it
Don't patch all 28 layers — that's a big intervention. Pick **one middle layer** for v0: layer 14. Reasoning:
- Early layers are doing token-mixing for syntax, late layers are doing output-shaping. Middle layers are where "facts" are retrieved (per recent interpretability work — induction heads cluster around layer 12-16 in 1.5B-class models).
- Single-layer patch lets us isolate effect on needle vs. other capabilities.

If v0 shows ANY positive signal, scale to all 28 layers and re-eval.

## Training: NONE (v0)
We use Qwen's existing Q, K, V projections. The block summaries are simple means. The selection is a top-k over dot products. Zero learnable parameters. **This is critical for our story** — "training-free retrofit" is much more compelling than "yet another distillation."

If v0 fails, v1 candidates:
- LoRA-adapted Q/K projections that learn better routing
- Learned block-summary networks (small MLP)
- Multi-head differential routing (different heads pick different blocks)

## Eval protocol
1. Apply patch to layer 14 of Qwen2.5-1.5B-Instruct.
2. Re-run needle eval at the failing cells: L=32768, depths 0.1, 0.3, 0.5, 0.7, 0.9, seeds=2 (10 trials). Compare against unpatched baseline (cycle 5 numbers: 5/10).
3. Sanity check: also run at L=4096 d=0.5 (where unpatched is 1.0) — patched should not regress.

**Success criterion:** ≥7/10 at L=32768 (vs unpatched 5/10) AND no regression at L=4096. That's sufficient signal to invest in v1.

## Risks
- Block-mean is too coarse → key tokens within a block dominated by neighbors → wrong block scores high.
- Block size 256 too big — needle is one sentence, ~40 tokens. Most of the block is irrelevant filler. Shrink to 64 or 128 if v0 fails.
- k=8 too small at very long context. Scale with seq_len: `k = ceil(8 + log2(seq_len/4096))`.

## What this is NOT
This is not "competitive with SubQ at 1M tokens." This is a 1-week probe to see if surgical sub-quadratic selection helps an off-the-shelf 1.5B model. If yes, build v1. If no, learn what's needed.
