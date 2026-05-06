# Phase 1 Recommendation — Pick a Direction

Date: 2026-05-06 · GPU: 1× L40S 46 GB available ~2 months · Researcher: 1 (you, part-time) + me.

## TL;DR
**Recommended: Option B — Mamba-Hybrid retrofit on Qwen2.5-1.5B with a memory-tier integration angle.**

Because: it's the only option where (a) the proof-of-concept already exists, (b) compute fits our L40S, (c) the original-contribution angle (memory integration) directly addresses the user's actual pain (RAG is bad for agents).

## Scoring rubric
Each option scored 1–5 on four axes:
- **Compute fit** — can we actually run this on 1× L40S 46 GB in <8 weeks?
- **Retrofit viability** — does prior work prove or strongly suggest the recipe works?
- **Novelty** — would the resulting work be a real research contribution in mid-2026?
- **Eval signal** — will the final number unambiguously say "this worked" or "this didn't"?

## Option A — NSA retrofit on Qwen2.5-1.5B
Apply NSA's three-branch attention (compression + selection + sliding) on top of a small Qwen base, continued-pretrain for 5–10 B tokens, eval RULER and needle-in-haystack.

| Compute fit | Retrofit | Novelty | Signal |
|---|---|---|---|
| 3 (tight, no reference kernels) | 2 (untested, paper claims it doesn't work) | **5** | 4 |

- **Pros:** Highest novelty. Either result is publishable ("NSA retrofit works" or "NSA retrofit fails as predicted, here's why"). Directly addresses an open question raised by the SubQ launch.
- **Cons:** No reference Triton kernel — we'd burn 1–2 weeks on infra before training. K/V projection tripling adds complexity. Risk of just reproducing the paper's negative result.

## Option B — Mamba-Hybrid retrofit + memory integration ⭐
Reproduce MambaInLlama-style distillation on Qwen2.5-1.5B (or 3B if memory permits), reaching ~75% Mamba layers. Then add an explicit external memory tier (token-addressable KV store) with NSA-style selection feeding into the few remaining attention layers.

| Compute fit | Retrofit | Novelty | Signal |
|---|---|---|---|
| **5** | **5** (paper + code public) | 4 | **5** |

- **Pros:** Proven recipe + public code. ~10-day baseline reproduction. Memory-tier addition is genuinely novel and directly serves the user's agent/RAG problem. Natural length extrapolation (20× distill length) means a 16k distill gets us 320k inference for free. Final eval is unambiguous: needle accuracy + agent task success vs RAG baseline.
- **Cons:** Less novel than Option A on architecture front. We're reproducing + extending, not inventing.

## Option C — LongLoRA + YaRN on Qwen2.5-7B
Use LongLoRA-style training tricks + YaRN to extend Qwen2.5-7B from 128k → 1M context.

| Compute fit | Retrofit | Novelty | Signal |
|---|---|---|---|
| 4 | 5 (every model does this) | 1 | 3 |

- **Pros:** Easiest. Working model in <1 week.
- **Cons:** Not a research contribution in 2026 — every frontier lab already does this. Inference still O(n²). Doesn't actually solve "RAG is bad" because attention cost doesn't scale.

## Why Option B wins for *this* researcher in *this* moment
1. **Aligned incentives.** User is building agents and an agent harness in parallel. Option B produces a model that the harness can use immediately — long context + cheap inference + memory integration is exactly what the harness needs. The research and the product feed each other.
2. **De-risked.** The MambaInLlama recipe is published, code is open, base checkpoints exist. We won't burn 2 weeks debugging Triton kernels before we know the architecture works.
3. **Fits the GPU.** Qwen2.5-1.5B distillation on 1× L40S is a real number we can hit. Going to 3B is stretchy but possible with grad checkpointing. We don't have to fight the hardware.
4. **Original contribution sits on a known-good base.** If the memory-tier extension turns out to be a dead end, we still walk away with a working hybrid retrofit on a new base architecture (Qwen2.5 vs MambaInLlama's Llama-3/Zephyr) — that alone is a workshop paper.
5. **Connects to SubQ.** SubQ's gimmick is sparse attention. Our gimmick is hybrid + memory. Different bet, different story, harder for them to commodify.

## What we'd build (preview of experiment plan)
- **Base:** Qwen2.5-1.5B-Instruct (start) → Qwen2.5-3B if 1.5B works
- **Recipe:** MambaInLlama stepwise distillation (every 2 → every 4 layers replaced with Mamba blocks, freeze MLP, distill from teacher = original Qwen)
- **Distillation data:** ~5–10 B tokens from FineWeb-Edu / RedPajama-V2 high-quality slice
- **Add:** memory-tier with NSA-style block-selection over a paged external KV store, feeding the residual attention layers
- **Eval:** RULER subset (1k, 4k, 16k, 64k, 256k), needle-in-haystack at increasing depths, plus a custom "agent-trace memory" eval (load 200k tokens of agent history, ask retrieval Qs)
- **Compute budget:** baseline reproduction ~7 days L40S; memory-tier addition + eval ~7–14 days. Total Phase 2 budget ≈ 3-4 weeks of intermittent training.

## Decision needed from you
Pick A, B, or C. Or push back on the framing — maybe there's an Option D I missed (e.g. "skip the model entirely, build the memory layer first as a pure systems contribution").

If you go with B, I'll write up the full experiment plan (papers/02-experiment-plan.md) with concrete success criteria and a compute budget breakdown.
