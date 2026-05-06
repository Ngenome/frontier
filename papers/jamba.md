# Jamba — Hybrid Transformer-Mamba MoE (AI21, 2024 → ICLR 2025)

**Papers:** [Jamba arXiv:2403.19887](https://arxiv.org/abs/2403.19887) · [Jamba-1.5 arXiv:2408.12570](https://arxiv.org/abs/2408.12570)
**Weights:** [Jamba-v0.1 on HF](https://huggingface.co/ai21labs/Jamba-v0.1) (Apache 2.0)

## Core idea
Replace most attention layers with **Mamba (SSM) layers**, keeping a few attention layers for in-context retrieval. Mamba has constant-memory state and linear-time inference; attention layers handle whatever Mamba can't.

## Architecture
- Block of `l = 8` layers: **1 attention : 7 Mamba** (a:m = 1:7) + MoE every 2 layers.
- 16 experts, top-2 routing.
- Original Jamba: 52B params total, 12B active. Fits in one 80GB GPU at bf16.
- Context: 256k tokens (longest open-weight at release).

KV cache savings: only the 1-in-8 attention layers cache anything → **~8× smaller KV cache** vs vanilla.

## Retrofit angle — important
The original paper trains from scratch. **But** the search surfaced Together AI's [MambaInLlama](https://github.com/jxiw/MambaInLlama) line: distill a pretrained Llama-3-8B-Instruct into a hybrid by *replacing 75% of attention layers with Mamba blocks* and continued pretraining + distillation. This means:

- Hybrid retrofit works.
- The recipe is published and the base distilled checkpoints exist on HF.
- ~10–20B tokens of distillation gets quality close to the original.

## Results (original Jamba)
- Comparable to Mixtral-8x7B and Llama-2-70B on standard benchmarks.
- 256k context with reasonable degradation curves.
- 3× throughput vs Mixtral at 128k.

## Code
Hugging Face transformers integration exists. Mamba-2 was tried in Jamba-1.5 but Mamba-1 retained.

## Cost realism (1× L40S, 46 GB)
- Cannot train Jamba-52B (too big).
- **Can** retrofit a 7B-class dense model into a hybrid via MambaInLlama-style recipe at 8B params. Tight on memory (Mamba state + a few attention layers + MoE if any). Doable without MoE.
- Continued-pretrain budget: 10–20B tokens, ~2–3 weeks on L40S with mixed-precision + grad checkpointing.

## Risks
- Mamba SSMs have known weaknesses in associative recall (Zoology paper). The few attention layers are supposed to fix that, but the right ratio is empirical.
- Implementation: needs `mamba-ssm` and the selective-scan CUDA kernel. Has worked on H100/A100; L40S should be fine but verify FP8/BF16 codepaths.
