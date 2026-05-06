# MambaInLlama — Distill Transformer → Hybrid Mamba (Wang et al., NeurIPS 2024)

**Paper:** [arXiv:2408.15237](https://arxiv.org/abs/2408.15237) · [Code](https://github.com/jxiw/MambaInLlama) · [Together AI blog](https://www.together.ai/blog/the-mamba-in-the-llama-distilling-and-accelerating-hybrid-models)

## Why this paper is decisive for our project
**It's a published, code-released, working recipe to retrofit a dense Transformer into a hybrid Mamba model.** Specifically a Llama-3-8B-Instruct → hybrid with 75% of attention layers replaced by Mamba blocks. This is the closest thing in the literature to what we want.

## The trick — weight initialization
A Mamba block needs `B`, `C`, `X` projections. They map them from the existing attention's `K`, `V`, `Q` projections respectively. That's free initialization that captures the existing token-mixing behavior. New params are just the learned `A` and `Δ` SSM parameters.

## Stepwise distillation
Replace every-2-layers, distill, then every-4-layers, distill again, etc. Better than one-shot replacement.

Multi-stage pipeline: **progressive distillation → SFT → DPO**, mirroring standard LLM post-training.

## Compute used by the paper
- **8× A100 80 GB for 3–4 days** to distill Llama-3-8B-Instruct.
- Total ≈ 640 GB·VRAM × 80 hours = ~50,000 GPU-hours of effective capacity.

## Compute realism on 1× L40S (46 GB)
- Their setup: ~640 GB total VRAM. Ours: ~46 GB. ~14× less capacity.
- Direct reproduction of 8B distillation is **not feasible** — out of memory, would take 1–2 months.
- Feasible target: **distill Qwen2.5-1.5B or Qwen2.5-3B** into a hybrid in ~7–10 days. This gives us a real working model and a baseline we own.

## Results (paper)
- AlpacaEval 2 LC win rate 29.61 vs GPT-4 (Llama3-8B → hybrid).
- MT-Bench 7.35 — surpasses any 8B linear RNN model trained from scratch on trillions of tokens.
- **Needle-in-haystack: near-perfect at 20× the distillation context length** (natural length extrapolation — huge for our goals).
- Inference throughput: up to 5× over the dense baseline.

## What this changes for our roadmap
1. **Retrofit is feasible and proven** — kills the "must train from scratch" objection.
2. **A 1.5B–3B hybrid Qwen retrofit is a tractable baseline** for our L40S.
3. We have a public code anchor — we don't have to build distillation infra from scratch.
4. The natural length extrapolation result is the most exciting part: distill at 8k, get 160k+ for free.

## Where original contribution would come in
MambaInLlama is the baseline. Original-contribution angles:
- (a) **NSA-style sparse attention in the residual attention layers.** They left attention untouched in 25% of layers; we could make those layers themselves cheap.
- (b) **Selection mechanism in Mamba's state.** Mamba's selectivity is input-dependent but doesn't have explicit retrieval; could we add NSA-selection over a long external KV?
- (c) **Memory-tier integration.** Build the hybrid model with a cooperating external retrieval/memory system from the start.
- (d) **Reproduce on Qwen2.5 (paper used Llama-3, Zephyr).** Cross-architecture retrofit study.

(c) is the angle most aligned with the user's actual pain (RAG is bad, agents need memory). (a) is the cleanest pure-research contribution.
