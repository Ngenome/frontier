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

## Cycle 3 — DONE ✅
- Diagnosed cycle-2 install failure: pip build-isolation. Fix = `--no-build-isolation`.
- HF token confirmed present.
- Retry install backgrounded as bash id `boifpsxvc` (mamba-ssm + causal-conv1d, no isolation, ~10-20 min).

## Cycle 4 — DONE ✅
- mamba-ssm 2.3.1 + causal-conv1d 1.6.1 installed.
- Hybrid load BLOCKED on gated `meta-llama/Llama-3.2-3B-Instruct` — see memory `blocker_hf_llama_access.md`. User must request access on HF.
- Sanity-checked mamba_ssm with `state-spaces/mamba-1.4b-hf` — loads + generates fine.
- Built `code/eval/needle.py` (base-model-agnostic needle eval).
- **Qwen2.5-1.5B baseline: 17/18 (94%) at 1k/4k/8k.** One miss is eval-bug, not model error.

## Cycle 5 — DONE ✅
- Patched needle.py with regex extraction.
- Qwen2.5-1.5B baseline: drops at 32k shallow depths (d=0.1: 0/2). 16k mostly perfect.
- Qwen2.5-3B baseline: perfect at 32k (49/50 total).
- Found Bamba-9B (IBM) — non-gated open hybrid Mamba2+attention. Skip the gated-Llama path entirely.

## Cycle 6 — DONE ✅
- Bamba-9B (v0) smoke-tested. Greedy decoding fails on base model (degenerate `'1.1...'`). Sampling works.
- **`ibm-ai-platform/Bamba-9B-v2` has 256K native context** — perfect base for our research.
- Saved SSA reference memory.

## Cycle 7 — DONE ✅
- Bamba-9B-v2 loads + runs but base model can't retrieve (0/8 needle hits, all lengths). No instruct variant exists. Self-SFT not in scope right now.
- Pivoted: **Qwen2.5-1.5B is the primary research target.** Already-shown failures at 32k (confirmed cycle 5) are the signal we need to recover.

## Cycle 8 — NEXT
**Goal:** Begin memory-tier prototype on Qwen2.5-1.5B. Smallest possible MVP that we can measure.
1. Read `papers/00-recommendation.md` and the SubQ memory; sketch the design tradeoffs.
2. Write `papers/03-memory-tier-design.md` — focus on: (a) which layer(s) get the memory-tier, (b) what's the *selection mechanism* (must be sub-quadratic per the SubQ critique we accepted), (c) interface — does the memory tier replace attention or augment it, (d) training-free vs trained.
3. **First MVP candidate:** for ONE attention layer in Qwen2.5-1.5B (probably last or middle layer), add a top-k block-attention pass. The selection is: chunk K/V into blocks of 256 tokens, score each block by a single attention probe (query mean . block-mean), keep top-k blocks, attend densely within those. Cost: O(n / 256) for selection + O(k × 256 × seq_len) for selected attention. With k=8, n=131072: 512 blocks scored + attend over 2048 positions. Sub-quadratic.
4. Implement as a transformers attention monkeypatch — no model retraining for v0. Measure: does Qwen2.5-1.5B + memory-tier-on-1-layer recover any of the 32k d=0.1 failures it had?
5. If yes: scale to more layers, more lengths.
6. If no: examine selection failures, iterate on selection mechanism.

## Reframed direction
Pure-transformer base (Qwen2.5-1.5B), surgical replacement of attention with sub-quadratic content-dependent selection. Bamba's 3-attention-layer design INSPIRES the surgical approach but doesn't constrain us. The angle is still: **show that Qwen2.5-1.5B's 32k-shallow failures recover with O(√n)-cost selection** — without retraining.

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
