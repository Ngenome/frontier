# Status & Options — Decision Memo for User

Date: 2026-05-06 · 11 autonomous cycles · ~0.4 GPU-hours used (cap 100)

## TL;DR
**Training-free sparse-attention retrofit on Qwen2.5-1.5B is dead.** Three live options below; pick one and I'll start cycle 12+.

## What we tested
1. **v0:** patch one middle attention layer with block-mean top-k selection. **Null** — same accuracy as baseline.
2. **v1:** patch all 28 layers, sweep block sizes (64/128/256). **Degrades** at 32k middle depths (block-mean dilutes the needle's signal in 256-token averages).
3. **v2:** patch all layers with block-MAX scoring (= optimal selection given current K's). **Identical to baseline.** Even perfect selection doesn't help.
4. **128k diagnostic:** baseline + v2 sparse-attn at 128k (4× training context). Both 0/4. Model emits hallucinated defaults like `'123456'`, `'2018.5.16'`.

## What we learned (the real findings)
- At 32k, Qwen-1.5B failures are **representation/decoding noise** (right characters, wrong format like `'64-LU64T25D'` for `'LU64-T25D'`). Sparse-attn can't fix character-level errors.
- At 128k, failures are **RoPE-extension breakdown**: the model's Q/K projections are out-of-distribution at positions past training (32k). Attention isn't pointing at the needle in the first place. Selection over wrong scores still gives wrong answer.
- Sanity check (k=1, no sink/recent → 0/0 everywhere) confirmed our masking plumbing works. The negative result is real, not a bug.

## The honest implication
Training-free attention surgery only helps when (a) the model has correctly-encoded K/V at every position AND (b) attention is genuinely diluted across many positions. Neither holds for Qwen-1.5B at any tested length. SubQ's success is plausibly because they trained the selection mechanism end-to-end, not just bolted it on.

## Three live options

### Option 1: Long-context-trained base
Use Qwen2.5-7B-Instruct (native 128k via YaRN, already trained) or `Qwen2.5-7B-Instruct-1M`. These have proper RoPE extension. Run sparse-attn surgery at 128k+ on a model that *can* attend correctly.
- **Pros:** keeps the "training-free" pitch.
- **Cons:** 7B is bigger (~14 GB bf16); slower trials. Might still find these models' attention is too good already (no headroom for sparse-attn to "help").
- **Time:** 2-3 cycles to get baseline + sparse-attn comparison.

### Option 2: Trained routing adapter (v3-a)
Tiny LoRA-style adapter on Q (1 Linear, ~1M params). Train for ~1 hour on synthetic long-context retrieval data. Learns to project queries into a "what to retrieve" space. Sparse-attn surgery uses the adapted queries.
- **Pros:** specifically attacks the OOD-Q problem.
- **Cons:** gives up "training-free." Limited training data variety.
- **Time:** 5-7 cycles (training infrastructure + run + eval).

### Option 3: Pivot to agent memory-tier
Stop fighting attention. Build an external paged KV / retrieval store that an agent queries via tool-use. The LLM stays inside its working context (8k-32k); the memory tier holds longer history. Direct match for your agent-harness pain.
- **Pros:** practical, ships, aligned with your harness work.
- **Cons:** less novel — closer to "RAG done well" than a research contribution.
- **Time:** 10+ cycles for a real prototype, but each piece is incremental and shippable.

## My recommendation
**Option 1 first, then probably Option 3 in parallel.** Reasons:
- Option 1 takes 2-3 cycles. If it shows ANY signal on a properly trained long-context model, the architecture work has legs. If it doesn't, we know training-free is dead at every scale.
- If Option 1 fails too, Option 3 is the right pivot — it solves your real problem (agent memory) without trying to compete with frontier-lab compute on attention research.
- Option 2 is interesting but premature without first confirming Option 1's null on a proper long-context base.

## What I will do without user input
Nothing more on the architecture front. Cycle 11+ will just re-read state files and idle until you respond. I'll continue to maintain memory and state but won't burn compute on a falsified hypothesis.

## Files for reference
- `papers/00-recommendation.md` — original direction (hybrid + memory tier on Bamba)
- `papers/03-memory-tier-design.md` — v0 design we tried
- `state/LOG.md` — full cycle-by-cycle history
- `logs/sparse_v0_compare.json`, `logs/sparse_v1_compare.json`, `logs/sparse_v2_compare.json`, `logs/sparse_at_128k.json`, `logs/diagnose_long.json` — raw eval data
- Memory: `reference_subq_ssa.md`, `blocker_hf_llama_access.md`, `project_long_context_research.md`
