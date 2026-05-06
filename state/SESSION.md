# Current Session State

**Last updated:** 2026-05-06 (cycle 1)
**Direction:** Option B — Mamba-hybrid retrofit + memory-tier (decided 2026-05-06; user delegated due to illness)
**User status:** sick, hands-off, do not interrupt

## Revised plan (after reading MambaInLlama README)
The repo has pretrained hybrid checkpoints (Llama3.2-Mamba-3B-distill, M1-3B, MambaInLlama_0_50). **Skip from-scratch distillation initially** — use their checkpoint as the base, focus our novel contribution on the memory-tier integration. Falls back to Qwen distillation later if needed.

## Phase 2 stages
- **2.1 — Baseline (target: 2-3 cycles).** Env setup, download Llama3.2-Mamba-3B-distill, run inference smoke test, measure baseline needle-in-haystack at 8k / 32k / 128k.
- **2.2 — Memory-tier prototype (target: ~5-7 cycles).** External paged KV store + NSA-style block selection feeding the residual attention layers (the 1-in-4 layers that stayed attention).
- **2.3 — Eval + iterate.** RULER subset, needle, custom agent-trace memory eval. Compare baseline vs +memory-tier.

## Cycle 1 (now) — status
- ✅ Decision: Option B
- ✅ MambaInLlama cloned to `~/frontier-research/code/MambaInLlama` on GPU
- ✅ README digested: stepwise alignment → KL distill → optional DPO; freezes MLP in stage 1
- ⏳ **Background:** conda env `frontier` install on GPU (torch 2.10+cu128, transformers 5.3, accelerate, datasets, bitsandbytes, wandb, einops). Started ~12:58 UTC. Bash ID: bm7bcr3r4.
- 🎯 Next: when env ready, smoke test = load Llama3.2-Mamba-3B-distill, run a forward pass on a short prompt, confirm tokens come out coherent.

## Resumption instructions for future-me
1. Read this file first.
2. Read `state/LOG.md` for what previous cycles did and any unresolved errors.
3. SSH to gpu-l40s, `cd ~/frontier-research`, `git log --oneline -5` to see GPU-side state.
4. Check `BashOutput` for any background bash IDs listed above.
5. Continue from "Next" bullet above.

## Safety reminders
- Only touch `~/frontier-research/` on GPU.
- No `rm -rf`. No conda env deletes outside `frontier`.
- Don't burn GPU time on speculative big runs without writing the plan in this file first.
- Don't TTS-beep the user — they're sick.
- Git commit on GPU + locally at end of each cycle.
