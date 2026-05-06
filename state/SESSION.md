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

## Cycle 8 — DONE ✅ (null result)
- Wrote design doc + monkeypatch + compare harness.
- Patched layer 14 only: **identical accuracy to baseline.** Patch fires (different junk on failures) but the focusing effect is washed out by 27 other diluted-attention layers.

## Cycle 9 — DONE ✅ (hypothesis falsified)
- v1 (block-mean, all layers): degrades at deep depths.
- Sanity (k=1): mask plumbing works.
- v2 (block-MAX): identical to baseline → optimal block selection ≠ recovery → dilution isn't the bottleneck on Qwen2.5-1.5B@32k.
- Re-read of cycle 5 failures: model has the chars, mangles formatting → representation/decoding noise, not attention focus.

## Cycle 10 — DONE ✅ (sharper falsification)
- 128k baseline failures are dilution-class (NONE, hallucinated defaults). Sparse-attn (b256/k8 and b64/k32) STILL doesn't recover (0/4 → 0/4 → 0/4).
- Root cause at 128k: RoPE extension breaks attention upstream. The K-projection at extended positions is OOD. Selection works on bad scores → still bad.
- **Training-free sparse-attn retrofit is firmly dead for Qwen-1.5B.**

## Cycle 15 — DONE ✅ (real signal!)
- Qwen2.5-7B-Instruct-1M (native 1M context) baseline 12/12 at 128k.
- v2 block-MAX preserves accuracy → architecture validates.
- v1 block-mean still corrupts → cheap summary is the bottleneck.

## Cycle 25 — NEXT (pivot to practical memory tier)
**Goal:** Build a minimal but robust agent memory tier that integrates with the user's harness work.

Sketch:
1. **Episodic log:** append-only JSONL of agent turns (timestamp, role, content). Provides temporal recall.
2. **Semantic retrieval:** chromadb or similar over chunks, with hierarchical summaries (per-turn, per-session, per-day). Avoids naive RAG's "lose context structure" problem.
3. **Structured fact store:** key-value with simple schemas; agent writes/reads via tool calls (e.g., `remember("user_name", "Kelvin")`).
4. **Agentic retrieval API:** model decides what to fetch via tools. Hierarchical drill-down: scan summaries → expand relevant chunks → return.

Concrete output:
- `code/memory/__init__.py` with `MemoryTier` class
- Episodic, semantic, and fact-store backends
- Tool surface for agent integration (`remember`, `recall`, `search`, `summarize_history`)
- Smoke test on a fake conversation log

Cycles 25-30 worth of work, incremental. Each cycle commits something usable.

## Past Cycles 16-24 — DONE ✅
- v3 (cheap summaries on ALL layers): all fail.
- v3-late (cheap summaries on late N layers): **anchor_last3 = 6/6 perfect**. Sharp threshold; 7+ patched layers breaks.
- Late layers 25-27 do refinement — cheap selection works. Earlier layers need full Q·K.

## Cycle 18 — NEXT (locate threshold + selector comparison)
**Goal:** Map the boundary precisely. Run on 7B-1M @ 128k × 3 depths × 2 seeds:
1. anchor mode, last N layers for N ∈ {1, 2, 3, 4, 5, 6}. Find the exact threshold.
2. On last 3 layers (the working zone), test other selectors: block_mean, lsh, lowrank, v2_blockmax. Does the cheapest (anchor) really beat the alternatives?
3. Document compute savings and write `papers/05-late-layer-sparse.md` with the architectural story.

This is now a REAL research direction with a publishable finding (sparse selection works only in late layers; early layers need full attention).

## Cycle 19+ preview (don't start)
- Generalize: test on 256k context (use bf8 quant or smaller model variant) and on RULER subset (multi-hop, not just needle).
- Build proper sparse-attention kernel using FlexAttention to get the actual latency win.
- Possible publication target: workshop paper on "Late-Layer Sparse Attention: When and Where Cheap Selection Works".
**Goal:** find a CHEAP block-scoring mechanism that preserves accuracy. Sub-quadratic AND signal-preserving.
1. **v3-a: signed random projection LSH on K.** Project each K vector to 16 random hyperplanes → sign bits. Block summary = bit-majority within block. Score query similarly, compare in Hamming space. Cost: O(n × 16) for projection, O(n_blocks × 16) for scoring. Cheap. Implement, test on 7B-1M at 128k.
2. **v3-b: low-rank projection of K to 16-dim, then block-MAX in that space.** Cost: O(n × 16) for projection + O(n × 16) for block-MAX (still has full per-token cost, just on smaller dim). Cheaper than full Q·K (head_dim=128 → 16 = 8x speedup).
3. **v3-c: anchor token per block (first or learned-pool).** Take K of first token per block as block summary. Cost: O(n_blocks × head_dim) for scoring. Very cheap. Test if this alone preserves accuracy.
4. Run all three on 7B-1M at 128k × 3 depths × 2 seeds. Compare against v1 (1/6) and v2 (6/6).
5. Document; commit.

## Cycle 17 preview (don't start)
- Whichever v3 wins, scale evaluation: more trials, more lengths, multi-needle.
- Then real efficiency benchmark: implement the winning selector with proper sparse-attn kernels (FlexAttention) and measure actual latency win at 128k+.
**Goal:** Pick the next bet without burning more compute on the dead path. Three live options — pick ONE:

1. **Pivot to a long-context-trained base.** Use Qwen2.5-7B-Instruct (native 128k via YaRN already) or Qwen2.5-14B-Instruct-1M (native 1M context). On these, sparse-attn surgery at 128k+ would test on a model where attention IS pointing at the needle. Pros: keeps the training-free angle. Cons: 7B/14B is bigger; more compute per trial.

2. **Trained routing adapter (v3-a).** Tiny adapter on Q (1 Linear, ~1M params), trained for ~1 hour on synthetic needle data, learns to project queries into a "this is what to retrieve" space. Then run sparse-attn surgery at extended context. Pros: Specifically attacks the OOD-Q/K problem. Cons: gives up the training-free pitch.

3. **Reframe to agent-memory-tier.** Don't try to fix attention. Build an external paged KV/retrieval system that the agent calls via tool-use. Treat the LLM as a context-bounded reasoner that uses the memory tier deliberately. Pros: aligned with user's actual agent-harness work. Cons: less novel, more like RAG-done-right.

**Action this cycle:** read papers/ + SESSION + LOG + the user's reaction (when they next surface). Don't start any of these without a green light — direction matters more than iteration here.

## Honest status (2026-05-06, ~3.5h cycle time, 0.4 GPU-hrs)
- Strong negative result on training-free sparse-attn for small base models. Documented and reproducible.
- Without user input, cycle 11 just stalls — the decision is theirs to make. Will write up a clear summary memo for them to react to.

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
