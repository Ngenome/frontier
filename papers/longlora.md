# LongLoRA — Efficient Long-Context Fine-Tuning (Chen et al., ICLR 2024)

**Paper:** [arXiv:2309.12307](https://arxiv.org/abs/2309.12307)
**Code:** [github.com/dvlab-research/LongLoRA](https://github.com/dvlab-research/LongLoRA)

## Core idea
Two cheap tricks to extend context of an existing dense model with LoRA:

### 1. Shifted Sparse Attention (S²-Attn) — training-only
- Split sequence into groups of size G (e.g. 2048 for 8k training).
- In half the heads, shift tokens by G/2 before grouping → information leaks across group boundaries.
- Compute **dense attention within each group only**.
- Approximates full attention, ~2 lines of code, no inference change.
- At inference: full dense attention restored (so still O(n²) at infer time).

### 2. LoRA+ for context extension
Standard LoRA on `Wq, Wk, Wv, Wo` is **insufficient** for long-context adaptation. LongLoRA additionally **unfreezes embeddings + norm layers** (`requires_grad=True`). Tiny extra params, big quality lift.

## Results
- Llama-2-7B: 4k → **100k context** on 8× A100 80GB.
- Llama-2-70B: → 32k on 8× A100.
- Perplexity on PG19 / proof-pile **matches full fine-tuning** at much lower cost.
- LongAlpaca instruction dataset released alongside.

## Cost realism (1× L40S, 46 GB)
- 7B base + LoRA + 32k context fits with grad checkpointing + 8-bit Adam.
- Probably **the easiest baseline to run** in this lit review. ~1–3 days on L40S to get a working 32k-context Llama/Qwen LoRA.

## Limitations for our goals
- **Inference is still quadratic** — only training is sped up. So LongLoRA gives you a longer-context model but doesn't help with serving cost or pushing past ~64k–128k inference where memory becomes the wall.
- This isn't a new architecture; it's a fine-tuning recipe. For "build a frontier efficient long-context model" it's not the answer. For "I need 32k–100k context fast on a single GPU" it's perfect.

## Where it fits
**Baseline / dependency.** Use LongLoRA-style training tricks (S²-Attn during training, unfreezing norm/embed) inside whichever architecture we ultimately pick. They compose with NSA, Mamba-hybrid, or YaRN.
