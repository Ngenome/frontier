# YaRN — RoPE Context Extension (Peng et al., 2023)

**Paper:** [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) · [Code](https://github.com/jquesnelle/yarn) · [EleutherAI blog](https://blog.eleuther.ai/yarn/)

## Core idea
Extend a RoPE-based model's effective context by reshaping positional frequencies + scaling attention temperature. Two ingredients:

### 1. NTK-by-parts interpolation
RoPE has high-frequency dims (encode local position) and low-frequency dims (encode global position). PI scales all dims uniformly → wrecks high-freq dims. NTK scales unevenly. YaRN goes further: **partition dimensions into 3 bands** — extrapolate high-freq, interpolate low-freq, ramp linearly in the middle.

### 2. Attention temperature
Long contexts spread attention thin → softmax flattens. YaRN scales logits by `1/√t` (specifically by scaling the RoPE complex embedding by `√(1/t)`) to sharpen attention. Free side benefit: implementable as a single multiplicative tweak to RoPE, no code path change in attention.

## Results
- LLaMA-2-7B: 4k → 128k with **400–600 fine-tune steps**, ~0.1% of pretraining tokens.
- 10× fewer tokens, 2.5× fewer steps than PI.
- Mistral-7B: PPL 2.19 at 131k tokens with YaRN s=16 (vs blow-up at much shorter lengths for base).
- "Dynamic-YaRN" allows 2× extension at inference with no further training.

## Adoption
**Already used everywhere.** Qwen, DeepSeek, Llama, gpt-oss all use YaRN (or close variants) for their long-context releases. The DeepSeek NSA paper itself uses YaRN in phase-2 training.

## Cost realism (1× L40S, 46 GB)
- Trivial. ~hours of compute to extend Qwen2.5-7B from 32k to 128k or from 128k to 1M.
- Already integrated in transformers, vLLM, llama.cpp.

## Where it fits
**Not a research contribution by itself** in 2026 — it's table stakes. But it's a **necessary building block**: any architecture we build (NSA, hybrid, etc.) that needs to extend beyond its training length will use YaRN-style scaling. Treat as infra, not a candidate for the main experiment.

## Critical caveat
YaRN extends *position encoding* but does **nothing about attention's O(n²) cost**. A YaRN-extended Qwen at 1M context costs the same per-token as full attention at 1M context. This is why Subquadratic / NSA / Mamba-hybrid actually matter: they attack the cost, not just the position embedding.
