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

## Cycle 1 — DONE ✅
- Decision: Option B confirmed
- MambaInLlama cloned → `~/frontier-research/code/MambaInLlama`
- Conda env `frontier`: torch 2.10+cu128, transformers 5.3, numpy, accelerate, bitsandbytes, peft, datasets, wandb, einops, sentencepiece. CUDA True.
- Smoke test 01_qwen_baseline.py passed: Qwen2.5-1.5B → ppl 24.09, fwd 856ms, gen 32tok 894ms, 3.09 GB VRAM.
- Probed `JunxiongWang/Llama3.2-Mamba-3B-distill` config: it's `LlamaConfig` (not custom MambaConfig). Hybrid logic must live in modeling code via `trust_remote_code=True` or in their custom Python files. **Open: does loading need mamba-ssm package?**

## Cycle 2 — DONE ✅
- Identified loading API: `MambaTransformerHybridModelWrapper.from_pretrained()` from MambaInLlama/mamba/hybrid_wrapper.py.
- Wrote `code/smoke/02_hybrid_baseline.py` (uses sdpa fallback for attn).
- Started mamba-ssm + causal-conv1d install in background (bash id `b78pa2quq`).
- Open: HF gated access for `meta-llama/Llama-3.2-3B-Instruct`. Need token.

## Cycle 3 — NEXT
**Goal:** Get hybrid model loaded + first forward pass.
1. Check background install via `BashOutput b78pa2quq`. If still running, wait next cycle.
2. If install succeeded: check HF token on GPU — `ssh gpu-l40s 'cat ~/.cache/huggingface/token 2>/dev/null; env | grep -i HF'`. If no token, save a project memory flagging the blocker and switch base to Qwen2.5-3B (non-gated) — distill ourselves on the easier path. (Yes, this changes the plan slightly — but unblocks us.)
3. If install failed (compile error): try `pip install mamba-ssm --no-build-isolation` or pin a specific version `mamba-ssm==2.2.2`.
4. Once load works, run `python code/smoke/02_hybrid_baseline.py` and capture: load time, layer breakdown (attn vs mamba), VRAM, fwd ms, ppl.
5. Update LOG.md + SESSION.md, commit.

## Cycle 4 preview (do not start yet)
- Needle-in-haystack at 1k / 4k / 16k on the hybrid base. Use a synthetic eval (random key in random position, ask model to retrieve).
- Compare to Qwen2.5-1.5B baseline at same lengths.

## Cycle 3+ targets (preview — DO NOT DO YET)
- Needle-in-haystack at 1k, 4k, 16k context on the loaded hybrid
- RULER subset eval (start with 4 categories: niah_single_1, vt, fwe, qa_1)
- Then: design memory-tier prototype

## Autonomous-loop protocol — every cycle MUST do
1. **Read first:** `state/SESSION.md` (this file) + `state/LOG.md` tail. Don't proceed without them.
2. **Stop check:** `[ -f /home/kelvin/coding/ai/frontier/state/STOP ] && exit` (locally) AND `ssh gpu-l40s '[ -f ~/frontier-research/state/STOP ] && echo HALT'`. If either says halt, do not work this cycle.
3. **Budget check:** Read `state/BUDGET.md`. If GPU-hours used > 100, halt and request user approval.
4. **Bounded work:** Pick ONE concrete next step from "Cycle N — NEXT" section. Do it. Don't go beyond.
5. **Update state:** Append to LOG.md. Update "Cycle N — NEXT" → DONE, write next "Cycle N+1 — NEXT".
6. **Commit:** `git add -A && git commit` locally. Same on GPU. Always.
7. **No TTS** unless you hit a hard blocker user must resolve. User is sick.

## Safety
- Only `~/frontier-research/` on GPU. No `rm -rf`. No deleting envs other than `frontier`.
- Hugging Face cache lives at `~/.cache/huggingface` on GPU — that's fine to fill, just monitor disk.
- If a script runs >30 min without checkpointing, kill it and rethink.

## STOP file
User can halt me at any time by:
- Locally: `touch /home/kelvin/coding/ai/frontier/state/STOP`
- On GPU: `ssh gpu-l40s 'touch ~/frontier-research/state/STOP'`

I check both at the start of every cycle.

## Cron
Durable cron job created via CronCreate, every 17 min, `<<autonomous-loop>>` sentinel. Auto-expires in 7 days.
