# NSA — Native Sparse Attention (DeepSeek, ACL 2025)

**Paper:** [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) · Yuan et al. · DeepSeek + PKU + UW

## Core idea
Three parallel attention branches per query, combined by a learned gate:
1. **Compression** — aggregate every `l=32` consecutive K/V tokens with stride `d=16` via a learned MLP (with intra-block position encoding). Produces a coarse, downsampled KV stream.
2. **Selection** — score each `l'=64`-token block using attention weights from the compression branch, keep top `n=16` blocks (∼1024 fine tokens). Plus 1 fixed initial block + 2 fixed local blocks.
3. **Sliding window** — last `w=512` raw tokens.

Gate: small MLP on query → sigmoid → 3 scores. Outputs combined per Eq. 5: `o = Σ_c g^c · Attn(q, K^c, V^c)`.

## KV interface — **important**
NSA uses **independent K/V projections per branch** (3× the K/V parameter count of vanilla attention). This is why the paper claims retrofit doesn't work cleanly: a full-attention checkpoint has one set of K/V; NSA wants three sets, with the compression branch K being learned-pooled, not raw.

## Training recipe
- Phase 1: 270 B tokens at 8k seq length
- Phase 2: continued pretrain + SFT at 32k with YaRN
- 27B-param model; all training "from scratch with NSA architecture"
- Optimizer/LR not stated (infer AdamW + standard cosine)

## Results
| Benchmark | Full attn | NSA | Δ |
|---|---|---|---|
| MMLU | 0.567 | 0.565 | −0.002 |
| GSM8K | 0.486 | 0.520 | +0.034 |
| MATH | 0.263 | 0.264 | +0.001 |
| LongBench avg (32k) | 0.437 | 0.469 | +0.032 |

Needle-in-haystack: perfect at 64k. **Paper stops at 64k — no 128k+ numbers, no RULER.**

## Speedup (Triton kernels, vs FlashAttention-2)
- 8k forward 2×, backward 1.5×
- 32k forward 5.5×, backward 3.5×
- 64k forward 9×, backward 6×
- Decoding @ 64k: ~11.6× (KV-load-bound)

## Ablations
**Sparse — paper has no proper ablation removing individual branches.** Only comparisons against alternative *selection strategies* (ClusterKV, Quest, aux-loss). Block-size sweep also missing. This is a real gap for anyone designing variants.

## Code
**No official release.** Triton kernels described in §3.4 but not published. Multiple community reimplementations exist (verify quality before depending).

## Retrofit feasibility — the big question
- Paper's stance (§2.3): native sparsity must be built-in; retrofit degrades performance.
- But the failure mode they cite (§2.2) is *post-hoc top-k masking on a model trained dense*. That's not what we'd do — we'd do **continued pretraining with the NSA architecture** initialized from a dense checkpoint.
- Follow-up work like NOSA (2510.13602) and "Optimizing NSA with Latent Attention" (2511.00819) suggest the design space is still active.
- **Open question for our experiment:** does continued pretraining on say 5–20B tokens from a Qwen2.5-7B checkpoint with NSA-style branches recover quality? Nobody has published this.

## Cost realism for our setup (1× L40S, 46 GB)
- From-scratch 270B tokens: out of budget by ~100×.
- 1B-param from-scratch on 50B tokens: ~2–3 weeks of L40S, possible but probably too small to be interesting.
- **Continued pretrain Qwen2.5-7B + NSA-branches on ~5–20B tokens: feasible.** ~7–14 days L40S. This is the natural retrofit experiment and is also a publishable research question (does NSA retrofit work?).

## Key risks if we pick NSA
1. No reference code → ~1 week building Triton kernels or relying on community impl.
2. K/V param tripling → 7B base becomes ~7.5–8B params, still fits but tighter.
3. The from-scratch-only claim might be true. We'd be doing the experiment that proves/disproves it. Negative result is still publishable.
