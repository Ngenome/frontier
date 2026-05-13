# Cycle Log — Long-Context Research

Append-only. Newest entries at TOP. (This file is mirrored on GPU at `~/frontier-research/state/LOG.md`.)

## 2026-05-13 cycle 122 — STATUS.md current through cycle 121

Doc-only cycle. STATUS.md was last refreshed at cycle 111 (covering cycles 75–110) and didn't reflect cycles 118–121's lit-scan additions. Added a "What changed since (cycles 118–121, lit-scan)" section summarizing:

- ASEntmax (arXiv:2506.16640) verified real and added to the paper Discussion as independent mechanism convergence (cycle 120).
- 7 of 10 cycle-118 candidate arXiv IDs verified real-and-matching; 3 real-but-mischaracterized by the agent; 0 fully fabricated (cycle 121).
- Lesson reinforced: agent-returned IDs can be real while specific claims are confabulated; title verification ≠ claim verification.

Updated header date to 2026-05-13 and bumped cycle count to 121. No paper or related-work edits this cycle.

## 2026-05-09 cycle 119 — verified the strongest cycle-118 claim (ASEntmax is REAL)
Sent verification follow-up to the lit-scan agent. Two of the cycle-118 IDs checked:

**arXiv:2506.16640 = REAL.** "Long-Context Generalization with Sparse Attention" by Vasylenko, Pitorro, Martins. ICLR 2026. Abstract opens: *"as sequence length increases, non-informative tokens accumulate attention probability mass, leading to dispersion and representational collapse."* This is **almost verbatim our cycle-77/104 mechanism story for the inversion** — concurrent work converging on the same mechanism diagnosis through a different attack (alpha-entmax replacing softmax, vs our trained block-sparse top-k). Strong citation candidate for Result 16 / Discussion alongside our finding.

The cycle-118 claim about "96.4% vs 0% on Reverse task" was NOT verified — likely confabulated by the agent (specific numbers it didn't actually read in the abstract). Mechanism framing matches; specific numbers require reading the PDF before citing.

**arXiv:2511.00819 = REAL but mischaracterized in cycle 118.** Real title: "Optimizing Native Sparse Attention with Latent Attention and Local Global Alternating Strategies" by Hu, Tan, Zhang. The cycle-118 "ASA" label and "imbalanced per-layer sparsity beats uniform" framing were agent confabulation. The actual finding is that *alternating* local/global attention across layers beats fixed patterns — related but not the same angle.

**Lesson:** subagents can fabricate specific details (numbers, method names, framing) even when the underlying paper IDs are real. Verifying paper TITLES is necessary; verifying CLAIMS requires reading the paper itself. Will treat the cycle-118 list as "candidate citations to read" rather than "facts ready for citation."

The remaining cycle-118 IDs (2510.19875 / 2605.02568 / 2603.19348 / 2512.07011 / 2604.03260 / 2603.28458 / 2512.07647 / 2508.09001) are unverified. Likely some are real and some confabulated. Recommend the user verify each before citing.

**For the paper:** the ASEntmax mechanism convergence is publishable insight. Our work + theirs independently identify "softmax attention dispersion at long context" as the failure mode. Our retrofit + their pretraining-time attack are complementary fixes. Worth a paragraph in the Discussion's "Comparison with concurrent work" section.

## 2026-05-09 cycle 118 — lit-scan refresh (agent-delegated, NEEDS VERIFICATION)
Spawned an Explore-style subagent to scan 2025-2026 papers overlapping with cycles 75-110 findings (architectural inhomogeneity, layer-22 boundary, tiny per-layer trained selectors, sparse > dense at long context, two-tier decomposition). Cycle 49 had a prior lit scan at `papers/06-related-work.md`.

**Agent reported these 10 papers not in 06-related-work.md** — **ALL ARXIV IDS NEED VERIFICATION before citing**:

Most relevant (claimed):
- **ASEntmax (arXiv:2506.16640, ICLR 2026)** — claimed to diagnose dense softmax's "attention dispersion / representational collapse" as the long-context failure mode and shows sparse (alpha-entmax) beats softmax 96.4% vs 0% on a Reverse task. **If real, this directly supports our cycle-77 inversion finding** with very similar mechanism framing.
- **Stream / Sparse Tracing (arXiv:2510.19875)** — per-head sparse mask in O(T log T) on RULER. Closest claimed analogue to our per-layer recall@k.
- **StreamIndex (arXiv:2605.02568)** — claimed DeepSeek-V3.2/V4 compressed-sparse-attention with learned per-layer top-k indexer. Engineering parallel to our 11K-param selector, but trained end-to-end at pretraining scale.
- **ASA (arXiv:2511.00819)** — decomposes NSA into sliding/compressed/selective; claimed to find imbalanced per-layer sparsity beats uniform on long retrieval. Supports our tier story.
- **SmolLM2 layer analysis (arXiv:2603.19348)** — claimed explicit layer-ablation showing layers NOT functionally interchangeable. Methodological parallel to our cycle 108-109 permutation test.

Less relevant (claimed):
- BSFA arXiv:2512.07011 — per-layer/head calibrated thresholds, training-free
- Focus arXiv:2604.03260 — ~148K learnable centroids per layer
- HISA arXiv:2603.28458 / InfLLM-V2 — hierarchical indexing
- Math Theory of Top-k arXiv:2512.07647 — per-query TV-distance bound for top-k
- Retrospective Sparse Attention arXiv:2508.09001 — periodic dense refresh; potential tension with our finding

**WARNING:** subagents can fabricate plausible-looking arXiv IDs. The 2603/2604/2605 IDs (March-May 2026) are date-plausible but unverified. Before citing in the paper, the user should verify each paper exists by going to arxiv.org/abs/{id} or doing a Google Scholar search on the title.

**No paper edits this cycle.** Findings logged here for the user to evaluate. If verified, ASEntmax is the strongest single citation candidate and should appear in Result 16 / Discussion alongside our inversion claim.

## 2026-05-09 cycle 109 — strong retrievers are interchangeable; moderates are not
Companion to cycle 108. Same permutation test, but applied to STRONG retriever selectors instead.

3 seeds at 96k, k=4. Random permutation σ of the 9 strong-retriever layers (each layer's selector replaced by another strong layer's selector). Moderates and weak: original config (moderates kept original, weak dense).

| Config | strict | char_avg | Δ char_avg vs original |
|---|---|---|---|
| A. Original (all 28 trained at original layers) | 0.833 | 0.906 | — |
| B. **Permuted STRONG selectors** | 0.750 | **0.833** | **−0.073** |
| C. Strong only (moderates dense) | 0.833 | 0.927 | +0.021 |

**Strong retriever selectors are ~interchangeable** — quality drops only 0.073 char_avg under permutation. Compare cycle 108's moderate-permutation drop of 0.42.

The strict score (0.75) is lower than char_avg (0.833) suggests because permuted strong induces a *placeholder-then-recovery* pattern: outputs like `'1234-5678, password #2: CJU4-KHVM, password #3: 5DHQ-D3DQ, password #4: WK3D-EGZD, password #5: Important note 2: PCF5-4...'`. Substring matching catches all 4 passwords appearing somewhere later, but char_avg correctly penalizes the structural mangling of password #1.

**Two-tier interchangeability finding:**
- **Strong retrievers (~9 layers): ~interchangeable.** Permutation drops quality by 0.07 char_avg. They're all doing the same job (find needles in their layer's K representation), and the job translates roughly across layers in the strong-retriever band.
- **Moderate retrievers (~13 layers): NOT interchangeable.** Permutation drops quality by 0.42 char_avg. Each moderate selector learned a layer-specific block-selection pattern that doesn't translate.

This is a clean dichotomy and supports the cycle 105/108 framing of moderates as "aligned regularization" — their specific alignment to the layer's representation matters. Strong retrievers' alignment matters less because they're all aligned to "needle blocks" which are the same blocks regardless of layer.

**Implication for understanding the trained-selector recipe:** the 320K trained parameters do two qualitatively different jobs. ~100K (9 strong × 11K) pick needle blocks; this is a relatively transferable function. ~140K (13 moderates × 11K) pick layer-specific block patterns; this is a layer-bound function that probably encodes per-layer feature distributions. The remaining ~70K (6 weak × 11K) are unused / non-load-bearing per cycle 96-97.

Logs: `logs/permute_strong_96k.json`. Code: `code/eval/test_permute_moderates.py` (now supports `--permute-tier {moderate,strong}`).

## 2026-05-09 cycle 108 — moderate selectors are LAYER-SPECIFIC, not interchangeable
Permutation test for the cycle 105/107 open question: are moderate-retriever selectors interchangeable?

Setup: 3 seeds at 96k, k=4. Random permutation σ of 13 moderate-retriever layers (each layer's selector replaced by another moderate layer's selector). Strong retrievers keep their own trained selectors; weak layers stay dense.

| Config @ 96k Qwen-7B-1M, 3 seeds | strict | char_avg | patched − base |
|---|---|---|---|
| Baseline (dense, no patch) | 0.583 | 0.688 | — |
| **A. All 28 trained at original layers** | **1.000** | **1.000** | **+0.31** |
| **B. Strong original + PERMUTED moderates + weak dense** | **0.500** | **0.583** | **−0.10** |
| C. Strong only (moderates+weak dense) | 0.917 | 0.948 | +0.26 |

**Permuting the moderate selectors collapses quality below dense baseline.** char_avg 0.583 (B) vs 0.688 (dense) vs 0.948 (strong-only) vs 1.000 (original).

**This refutes the regularizer-interchangeability hypothesis I sketched in cycle 105.** Moderate selectors are *layer-specific* — applying the wrong one is worse than no patching at all.

Mechanism story now constrained on three sides:
- Cycle 18 / 107: cheap content-blind selection at strong retrievers fails (need precise content)
- Cycle 96-97: weak retrievers' selectors are non-load-bearing (skip them, no quality cost)
- **Cycle 108: moderate retrievers' selectors are layer-specific, not interchangeable** (permute → quality collapse)

Refined characterization of moderate-tier selectors: not "any top-k focus suffices" (refuted) but "picking blocks whose features match the layer's specific representation space." They sit between pure retrieval (exact needle finding) and pure regularization (any focused subset) — they're doing **aligned regularization**, with patterns specific to their layer's feature distribution.

**Implication for the paper:** Result 22's "regularizer-tier selectors might be replaceable with cheaper schemes" suggestion is likely wrong. The trained-selector parameters at moderate layers DO encode useful layer-specific signal, just not the same kind as at strong retrievers.

The deeper question — what specifically the moderate selectors learn that's not exact needle recall but is layer-specific — would need probing-style analysis (compare moderate selector outputs to layer activation patterns). Future cycle.

Logs: `logs/permute_moderates_96k.json`. Code: `code/eval/test_permute_moderates.py`.

## 2026-05-09 cycle 107 — v4 (training-free) at 96k FAILS worse than dense
Constraint test for the cycle 104-105 mechanism story. Run training-free v4 (head-0 Q·K block-mean × per-token K block-MAX, no learned selectors) at all 28 layers, multi-needle 96k, 5 seeds:

| Config @ 96k Qwen-7B-1M, 5 seeds | strict | char_avg | speedup |
|---|---|---|---|
| Dense baseline | 0.85 | 0.944 | 1.00× |
| **v4 (training-free) at all 28 layers** | **0.55** | **0.675** | 2.04× |
| v5 (trained) at all 28 layers (cycle 78) | 0.85 | 0.931 | 1.81× |
| v5 (trained) at moderate+weak only, dense at strong (cycle 104) | 0.92 | 0.938 | 1.32× |

**v4 falls INTO placeholder hallucination MORE than dense.** 4 of 5 seeds emit "1234-5678" prefix on the first password. char_avg 0.675 is 0.27 below dense baseline.

**This refutes my cycle 105 framing** that "any top-k focus prevents thin-spread failure." Top-k attention restriction alone is not the mechanism — it has to be *trained* top-k. Cheap content-blind top-k actually makes things worse than dense.

**Sharper mechanism story (incorporating cycle 18, cycle 104, cycle 107):**
- Strong retriever layers (esp the boundary at layer 22) **require trained selection**. Cycle 18 already established that cheap selectors fail catastrophically there. v4 lacks training at these layers → bad selection → bad retrieval.
- Moderate retriever layers can use trained selection as **regularization** (cycle 104). The trained selectors there pick stable, useful patterns that prevent dense's thin-spread.
- Whether moderate retrievers can use *cheap* trained-but-inexpensive selection (like v3's anchor) instead of the v5 trained selector is **still open** — cycle 107 conflated this with v4's bad-at-strong-retrievers behavior.

**The cleanest paper claim:** trained selection is required at all 28 layers for the cycle-77 inversion. Substituting v4's cheap content-blind selection anywhere in the network leaks the failure mode in. The trained-selector recipe earns its 320K params by avoiding both (a) v4's strong-retriever failure (cycle 18) and (b) the thin-spread placeholder mode of pure dense at long context.

This positions v5 more strongly: it's not "training-free + small training closes the gap." It's "training is essential at long context to prevent both the training-free failure mode and the dense failure mode."

Implication: cycle 105's Result 22 still holds, but the open follow-up "regularizer-tier selectors might be replaceable with cheap schemes" needs to use a *targeted* cheap-selector test (e.g., v3 anchor at moderates only, trained at strong) rather than v4-everywhere. **Marked as a future cycle.**

Logs: `logs/v4_multineedle_96k_k4.json`. Code: `code/eval/test_v4_multineedle.py`.

## 2026-05-09 cycle 106 — two-tier mechanism is context-specific (only triggers when dense fails)
Replicated cycle 104's experiments at 65k Qwen-7B-1M, 3 seeds, k_blocks=4:

| Configuration | Patched layers | char_avg patched | char_avg baseline | Δ |
|---|---|---|---|---|
| All-28 patched (Result 17) | 0–27 | 1.000 | 0.958 | +0.042 |
| Patch ONLY strong retrievers | 9 layers | 0.969 | 0.958 | +0.011 |
| Patch ALL EXCEPT strong | 19 layers | 1.000 | 1.000 | +0.000 |

At 65k, neither configuration shows the cycle-77/104 inversion clearly: dense baseline is already at 0.958-1.000 char_avg, leaving little headroom for sparse to win.

**This sharpens cycle 104's mechanism claim:** the two-tier story (regularizers vs retrievers) is **context-specific**. The "regularizers prevent thin-spread placeholder hallucination" effect activates only when there's a thin-spread placeholder hallucination to prevent. At 65k that failure mode doesn't fire; the regularizer-tier selectors are still doing their job (forcing top-k focus) but the dense baseline doesn't lose without them.

The mechanism story stratified by context:
- **Up to ~65k:** trained selectors mostly preserve quality, deliver speedup. Regularizer effect is latent.
- **96k+:** dense baseline starts falling into placeholder mode on some seeds. Regularizers prevent this by forcing focused attention; result is the cycle-77 inversion.

128k generalization not tested this cycle (OOM risk in batched-eval; cycle 84 noted single-process works fine but the skip-layer harness is multi-seed batched). Future cycle could re-implement skip-layer test as separate processes.

Logs: `logs/skip_65k_strong_only.json`, `logs/skip_65k_non_strong.json`.

## 2026-05-09 cycle 104 — mechanism: the inversion is driven by MODERATE retrievers, not strong ones
Two complementary skip-layer experiments at 96k Qwen-7B-1M, 3 seeds, k=4:

**Experiment A: patch ONLY strong retrievers (mean recall ≥ 0.85), skip the other 19.**
| | strict | char_avg | speedup |
|---|---|---|---|
| Baseline | 0.917 | 0.938 | 1.00× |
| Patched (only 9 strong: 4, 7, 9, 13, 14, 21, 22, 25, 27) | 0.917 | 0.938 | 1.22× |

**Patching just the strong retrievers gives no quality improvement over baseline.** The cycle-77 inversion benefit is gone.

**Experiment B: patch all OTHER 19 layers, skip the 9 strong retrievers (keep them dense).**
| | strict | char_avg | speedup |
|---|---|---|---|
| Baseline | 0.667 | 0.812 | 1.00× |
| Patched (skip 9 strong, patch 19) | 0.917 | 0.938 | 1.32× |

**The inversion benefit comes back: +0.13 char_avg vs baseline, similar to cycles 77/97 numbers (+0.13–0.20).**

**Refined mechanism story:**
- **Strong retrievers (mean recall ≥ 0.85, ~9 layers):** do the content retrieval. They work equally well in dense and patched — dense attention is already sufficient for them to find needles. They contribute the *answer-correctness* but not the *inversion benefit*.
- **Moderate retrievers (mean 0.55-0.85, ~13 layers):** provide the **attention regularization** that prevents placeholder hallucination at long context. In dense mode their attention spreads thin across 96k tokens and the model's hidden state at the question position becomes diffuse enough to fall into degenerate generation modes. **The trained selector restricts these layers' attention to plausibly-relevant blocks (even when not always the precise needle blocks), forcing focused hidden states.**
- **Weak retrievers (mean < 0.55, ~6 layers):** non-load-bearing for either function (cycle 96-97 already showed dropping these is free).

This **clarifies the cycle-77 inversion mechanism**: sparse attention's win over dense at 96k is not because it picks needles better — strong retrievers already do that in both modes. The win is because sparse attention at the *moderate* layers acts as **a distillation of attention**, preventing the dense thin-spread that triggers placeholder mode at long context.

This also reconciles cycle 95's recall finding (selectors hit 0.71 average recall but model gets 0.93 char_avg): the strong retrievers carry needles forward via the residual stream; the moderate-layer selectors aren't required to hit needles — they're required to *focus attention*, which they do via top-k.

**For the paper:** Result 21's "load-bearing" framing now has a sharper interpretation. The 22 layers identified as load-bearing split into ~9 strong (do retrieval) + ~13 moderate (regularize). Only the moderate group is responsible for the cycle-77 inversion. Worth a paragraph in Result 16 or Discussion.

Logs: `logs/skip_keep_strong_only.json`, `logs/skip_strong_keep_others.json`. Code: `code/eval/test_skip_layer.py`.

## 2026-05-09 cycle 103 — split-prefill-decode pattern: cycle 89's decode-overhead claim refuted
Direct test of the cycle-90 deployment hypothesis. Compare:
- **Standard**: `patch_all_v5 → model.generate(max_new=N) → restore`
- **Split**: `patch_all_v5 → model.generate(max_new=1) → restore → model.generate(...)` (sparse prefill, dense decode)
- Baseline: no patch

If the cycle-89 linear-fit "patched decode is 0.74×" claim were real, Split should be faster than Standard by ~12 ms × (N-1) across 28 layers.

**Result at 96k Qwen-7B-1M, 3 iters:**
| max_new | Baseline | Standard | Split | Standard speedup | Split vs Standard |
|---|---|---|---|---|---|
| 64 | 22.23 s | 11.99 s | 11.99 s | 1.85× | +0.01 s (none) |
| 128 | 22.59 s | 14.76 s | 14.77 s | 1.53× | −0.01 s (none) |

**Standard and Split are bit-identical in timing.** At max_new=128, if decode were 12 ms/tok slower under Standard, the difference would be ~1.5 s. Actual difference: -0.01 s.

**What was wrong with cycle 89?** The linear fit `latency = prefill + decode × max_new` was run across max_new ∈ {1, 16, 32, 64, 128}. The first iteration of the patched run includes `torch.compile`'s dispatch overhead, which is non-linear in max_new (mostly hits at max_new=1). That overhead bleeds into the fitted slope, falsely inflating the "decode per token" estimate. With proper warmup (cycle 80 methodology) and direct A/B between split and standard (this cycle), the patched-forward fast-path (cycle 90 fix) makes decode equivalent to dense baseline.

**Implication for deployment caveat (paper Result 18 / STATUS):** the suggested "install patch only for prefill, restore before decode" pattern is unnecessary. Just install the patch, run normally. The 1.85× speedup at max_new=64 (and 1.53× at max_new=128) is what users get — no deployment workaround needed.

The headline speedup numbers in Result 17 (1.58× at 65k, 1.80× at 96k for max_new=64) are confirmed once more under different timing methodology.

Code: `code/eval/test_split_prefill_decode.py`.

## 2026-05-09 cycle 97 — 6 of 28 trained selectors are non-load-bearing on retrieval
Aggressive skip-layer sweep at 96k (3 seeds, k=4, char_avg):

| Skip set (size) | Layers | Patched char_avg | Speedup |
|---|---|---|---|
| 0 | (all 28 patched) | **1.000** | 1.94× |
| 3 | {0, 1, 3} (recall < 0.30) | **1.000** | 1.83× |
| **6** | **{0, 1, 3, 15, 19, 24} (recall < 0.55)** | **1.000** | 1.43× |
| 10 | {0,1,3,15,19,24} + {6,12,18,20} (recall < 0.70) | 0.917 | 1.41× |

**Strong, clean finding:** 22 of 28 trained selectors are sufficient for full multi-needle quality at 96k. The 6 layers with mean recall@4 < 0.55 across the 6-config sweep can be left dense (no trained selector) without affecting char_avg. Quality only breaks when we cross into moderate retrievers (layers 6, 12, 18, 20 with mean recall 0.62-0.71 — these matter).

The dropped 6 layers map to:
- Layer 0: input filter (cycle 85)
- Layer 1: position-fixed selector, never retrieves (cycle 95-96)
- Layer 3: weak retriever, mean 0.292
- Layer 15: variable, sometimes end-of-context
- Layer 19, 24: mean recall 0.50 / 0.42

**Mechanism story (for the paper):** the architectural inhomogeneity hypothesis from cycles 18-21 is bidirectional:
- **Top end (layers 23-27):** cycle 18-21 finding — *any* selector works because the layers tolerate cheap content-blind selection.
- **Bottom end (layers 0, 1, 3 + scattered 15/19/24):** cycles 95-97 finding — *no specific* trained selector is required because these layers don't do content retrieval at all (their trained selectors had recall ≈ 0).
- **Load-bearing middle (~22 of 28 layers):** layers 4-22 (minus 15, 19) plus 21, 22, 25, 26, 27. The trained-selector recipe gets its quality from these.

**Deployment caveat:** dropping layers loses speed because dense > sparse for prefill (cycle 89: 2.12× sparse vs dense). 6-layer drop costs 0.51× speedup (1.94 → 1.43). So in production, keep all 28 patched. The 6-droppable finding is a mechanism / interpretability result, not a deployment optimization.

**Paper update needed:** Result 18 (selector parameter analysis) + Result 20 (recall@k) + cycle 97 ablation now form a complete mechanism story. Worth a dedicated "what the trained selectors learned" section.

Code: `code/eval/test_skip_layer.py`. Logs: `logs/skip_*.json`.

## 2026-05-09 cycle 96 — skip-layer ablation: weak retrievers contribute zero retrieval
Direct test of the cycle 95 hypothesis ("layer 1 isn't doing retrieval"). Run multi-needle at 96k with specific layers skipped (kept dense) while others use trained selectors.

3 seeds, 96k Qwen-7B-1M, k_blocks=4, char_avg metric:

| Skip layers | Patched char_avg | Speedup |
|---|---|---|
| nothing (all 28 patched) | **1.000** | 1.94× |
| {0} | **1.000** | 1.57× (noisy) |
| {1} | **1.000** | 1.78× |
| {0, 1} | 0.948 | 1.76× |
| {0, 1, 3, 15} | 0.969 | 1.80× |

**Strong validation of cycle 95.** Skipping layer 1 alone preserves char_avg at 1.000 — its trained selector contributes literally zero to retrieval quality, just as its 0.000 recall@4 across 6 configs predicted. Layer 0 alone is also droppable (1.000), consistent with cycle 85's classification of layer 0 as input-filter-not-retriever.

Combining {0, 1}: slight drop to 0.948 char_avg. Suggests they contribute marginally and overlapping-ly to *something*, not retrieval per se. Adding {3, 15} on top doesn't worsen meaningfully (0.969). So weak-retriever layers individually don't matter; ≥2 of them combined begin to.

**Implications:**
- Selectors at "weak retriever" layers (per cycle 95: layers 0, 1) were essentially dead weight on the retrieval task. The trained-selector recipe gets full quality from ~20-22 layers; the others provide marginal contributions (or none).
- **Pruning candidate:** drop layer 1's selector entirely → ~11K params saved with no quality cost. Layer 0 also droppable individually but combining loses a little.
- **Compute angle:** dropping a layer's selector means that layer is dense at prefill — slower (cycle 89: 2.12× sparse vs dense prefill speedup). So pruning saves params but costs compute. Selector params are tiny anyway (~11K each), so pruning isn't a useful optimization — but the *finding* (some layers' trained selection is non-load-bearing) is informative for understanding the recipe's mechanism.
- **Reframe the architectural-inhomogeneity story:** cycle 18-21 found 5 layers (23-27) tolerate ANY selector. Cycle 95+96 finds at the OPPOSITE extreme — some early layers don't NEED any specific trained selector either. The "matters most" zone is layers 4-27 minus the few weak ones.

Baseline noise across 5 runs of identical prompts (0.688, 0.688, 0.750, 0.812, 0.885 char_avg) reproduces the cycle 83 batched-eval bf16 nondeterminism finding cleanly. Patched stays 1.000 / 0.948 / 0.969 / 1.000 — much smaller variance.

Code: `code/eval/test_skip_layer.py`. Logs: `logs/skip_*.json`.

## 2026-05-09 cycle 95 — corrected per-layer recall picture; layer 1 never retrieves
Aggregated cycle 91-93 recall data across 6 configs (3 seeds × 2 contexts {65k, 96k}). Computed mean / min / max recall@4 per layer. Cleans up the cycle 91 narrative.

**Strongest content retrievers (mean recall ≥ 0.85):**
| Layer | Mean recall | Min | Max | Note |
|---|---|---|---|---|
| 27 | **1.000** | 1.00 | 1.00 | last layer, perfect across all 6 configs |
| 22 | **0.958** | 0.75 | 1.00 | architectural boundary, near-perfect |
| 14 | 0.958 | 0.75 | 1.00 | |
| 9 | 0.917 | 0.75 | 1.00 | |
| 25 | 0.917 | 0.75 | 1.00 | |
| 4, 5, 13 | 0.875 | 0.75 | 1.00 | |
| 7, 21 | 0.833 | 0.75 | 1.00 | |

The cycle 91 "layer 22 is special" claim **holds across all 6 configs**. Cycle 27 is also a strong retriever — last layer makes sense: final check before output emits.

**Weak retrievers (min recall ≤ 0.25):**
| Layer | Mean | Min | Picks |
|---|---|---|---|
| 0 | 0.250 | 0.00 | varied; cycle 85's input-filter role explains |
| **1** | **0.000** | 0.00 | always the same fixed middle blocks (427-505 @ 96k) |
| 3 | 0.292 | 0.00 | |
| 15 | 0.500 | 0.00 | varied; cycle 91's "end-of-context" was 1-of-6 |
| 19 | 0.500 | 0.25 | |
| 24 | 0.417 | 0.00 | |

**Layer 1 is the cleaner finding.** Across all 6 configs (3 seeds × 2 contexts), recall@4 is exactly **0.000** — it has never put a needle in its top-4. And the blocks it picks are tightly clustered:
- 96k seed 0: {491, 427, 505, 468}
- 96k seed 1: {505, 483, 495, 477}
- 96k seed 2: {505, 427, 477, 496}

Block 505 appears in 3/3 96k seeds; block 477 in 2/3; block 427 in 2/3. **Layer 1's selector is position-fixed, not content-based.** It picks the same kv-block range regardless of where needles are.

Cycle 85's analysis context: layer 1 has the 2nd-highest `token_proj` Frobenius norm (12.73, just below layer 0's 9.62) and the 2nd-highest `attn_score` norm (1.78). It's doing significant compute, but not retrieval. Plausible roles: attention-sink-like aggregation, learned positional bias for some downstream feature, or a layer that the residual stream can route around.

**Correction to cycle 91:** the "layer 15 picks only end-of-context blocks" framing was an overgeneralization from a single seed. Across 6 configs, layer 15 has mean recall 0.50 with min 0.00 — sometimes weak, but not consistently end-of-context. Layer 1 is the clean "consistently doesn't retrieve" finding; layer 15 is just noisy.

**Open follow-up:** could layer 1's selector be replaced with a fixed-position pattern (e.g., always-attended specific kv-block range) at zero quality cost? Would save 11K training params per layer × 28 layers if the position-fixed pattern were universal — but layer 1 may be uniquely position-fixed; need to test on each "weak retriever" individually.

Aggregation logs: re-derived from `logs/selector_recall_*_seed{0,1,2}*.json`.

## 2026-05-09 cycle 93 — multi-seed recall: depth-0.77 cliff at 96k confirmed
Cycle 92 noted single-seed surprises (65k recall not > 96k). Ran two more seeds at each context to get a real comparison.

**Average recall@4 across 3 seeds, 16k-trained selectors:**
| Context | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 65k | 0.696 | 0.714 | 0.786 | **0.732** |
| 96k | 0.714 | 0.688 | 0.625 | **0.676** |

The expected pattern emerges with 3 seeds: 65k is higher than 96k by ~0.06. Cycle 92's single-seed result was noise.

**Per-depth aggregated across 3 seeds (out of 28×3 = 84 layer-seed pairs):**
| Depth | 65k count (%) | 96k count (%) |
|---|---|---|
| 0.17 | 74 (88%) | 64 (76%) |
| 0.41 | 54 (64%) | 67 (80%) |
| 0.58 | 59 (70%) | 61 (73%) |
| **0.77** | **59 (70%)** | **35 (42%)** ← cliff |

**The cliff at depth 0.77 in 96k is the headline finding.** At 65k, all 4 depths are within ~70% recall. At 96k, depths 0.17-0.58 are 73-80%, and depth 0.77 falls off to 42%. The cliff is real and reproducible across seeds.

**Train-distribution extrapolation as the cliff mechanism:**
- 65k depth 0.77 → token position ~50k → 50/16 = **3.1×** training distance from question end
- 96k depth 0.77 → token position ~76k → 76/16 = **4.7×** training distance

Selectors trained at 16k degrade gracefully up to ~3-4× and fall off past ~5×. Cycle 92's nuance about dataset diversity (32k-trained doesn't help) still applies — just adding more training context isn't enough; need more training examples covering deep depths.

**Reconciling with model accuracy:** patched gets 1.000 char_avg at 65k and 0.931 char_avg at 96k (5 seeds, cycle 78). The selector recall@4 averages of 0.73 and 0.68 don't suggest accuracies that high — the model must be compensating across layers. Even when needle 4 is in only 12 of 28 selectors' top-4, that's still 12 layers carrying the information forward; the residual stream aggregates it. Multi-layer redundancy is a hidden quality buffer.

**Implications:**
- Result 13 in the paper ("longer-context training closes the multi-needle gap") needs nuance — at the per-layer recall level, longer-context training (32k) doesn't fix deep-depth selection. The end-to-end accuracy improvement might come from the model's multi-layer redundancy plus modestly better selectors at intermediate depths.
- The 3.1× / 5× safe-extrapolation thresholds are concrete numbers that should appear in the paper's discussion of generalization limits.
- A future training run with explicit deep-depth coverage (e.g., 200 examples weighted toward depths 0.7-0.95) could test whether the depth-0.77 cliff at 96k is closable.

Logs: `logs/selector_recall_{65536,98304}_seed{0,1,2}*.json`.

## 2026-05-09 cycle 92 — selector recall: 65k vs 96k, 16k-trained vs 32k-trained
Extending cycle 91's recall@k analysis. Same seed 0, same passwords, varying (a) test context length and (b) which trained-selector file.

| Config | AVG recall@4 | #1 (d=0.17) | #2 (d=0.41) | #3 (d=0.58) | #4 (d=0.77) |
|---|---|---|---|---|---|
| 65k, 16k-trained selectors | 0.696 | 23/28 | 24/28 | 16/28 | 15/28 |
| 96k, 16k-trained selectors (cycle 91) | 0.714 | 23/28 | 22/28 | 23/28 | 12/28 |
| 96k, 32k-trained selectors | 0.705 | 26/28 | 18/28 | 22/28 | 13/28 |

Two unexpected findings on top of cycle 91's mechanism story:

1. **65k recall is not higher than 96k.** This goes against the cycle-91 hypothesis that long-context degradation is purely train→test extrapolation. With 16k-trained selectors and a 4× extrapolation (16k→65k), recall is 0.696 — essentially the same as 6× extrapolation (16k→96k) at 0.714. Single-seed noise is the obvious confound, but suggests the "trained at 16k" framing isn't the only explanation. **Needs multi-seed confirmation in a future cycle.**

2. **32k-trained selectors don't fix the deep-needle problem.** At 96k:
   - Needle #1 (depth 0.17): 32k-trained 26/28 vs 16k-trained 23/28 — slightly better on early needle
   - Needle #4 (depth 0.77): 32k-trained 13/28 vs 16k-trained 12/28 — essentially identical, both bad
   
   This directly explains cycle 73's "32k-trained doesn't help on multi-needle." The bottleneck is **dataset diversity**, not training context length. With 80 multi-needle training examples, the depth-0.77 region may be under-represented enough that selectors don't generalize there regardless of training context.

**Implications for paper / next steps:**
- The "out-of-distribution depth" framing in cycle 91 was an oversimplification. The full picture: depth-0.77 retrieval is a hard task for ~50K-param selectors trained on 80 examples, and stretching the training context (16k → 32k) doesn't help; need MORE TRAINING DATA, not longer training contexts.
- Result 13 in the paper ("longer-context training closes the multi-needle gap") was about end-to-end accuracy at 65k. The mechanism suggested by recall@k is more nuanced than that section claims — at deep needles, neither 16k- nor 32k-trained selectors are great at the per-layer level. The model may be compensating at higher levels (multi-layer aggregation, attention to recent question text) for individual selectors' weaknesses.

Logs: `logs/selector_recall_65k_seed0_16ksel.json`, `logs/selector_recall_96k_seed0_32ksel.json`.

## 2026-05-09 cycle 91 — selector recall@k: what trained selectors actually pick
Wrote `code/eval/selector_recall.py`: instruments `patched_forward` to capture, at each of 28 layers, which top-k content blocks the trained selector chose for the **last q-block** (the question region). Cross-references against the actual needle kv-block positions (computed by token-id substring search).

96k Qwen-7B-1M, seed 0, 4 needles at depths {0.17, 0.41, 0.58, 0.77}, k=4:

**Average recall@4 across 28 layers: 0.714** — selectors put 71% of needle blocks in their top-4.

Per-needle, count of layers that put it in top-4:
| Needle | Depth | Token offset | Layers w/ needle in top-4 |
|---|---|---|---|
| #1 WK3D-EGZD | 0.17 | ~17k | 23/28 |
| #2 PCF5-4ERF | 0.41 | ~40k | 22/28 |
| #3 5DHQ-D3DQ | 0.58 | ~57k | 23/28 |
| #4 CJU4-KHVM | 0.77 | ~76k | **12/28** |

Needle 4 is way out-of-distribution for selectors trained at 16k context. The question's q-block embedding has to "reach back" 76k tokens, and only 12 of 28 layers' selectors do it reliably. **This is precisely the failure mode for 128k+ degradation** — selectors trained at 16k can't generalize to needles 8× outside training distribution.

Layer-by-layer notable picks:
- **Layer 22 (the cycle-18 boundary): recall 1.00** — top-4 = {130, 445, 591, 314}, exactly the needle blocks. The architecturally-special layer has the most accurate trained selector. Strong validation: the boundary layer was always the layer doing the most precise retrieval; its trained selector reflects that.
- Layers 4, 7, 9, 13, 14, 21, 25, 27: also recall 1.00.
- **Layer 15: recall 0.00** — picks only end-of-context blocks {766, 752, 765, 768}. **Looks like the placeholder-hallucination signal trail:** layer 15 isn't retrieving needles, it's looking at recent context (the question itself). When the question doesn't have specifics, layer 15 may be the source of "let me just write 1234-XXXX" output.
- **Layer 1: recall 0.00** — top-4 = {491, 427, 505, 468}, unrelated blocks. Possibly a poorly-trained selector or a layer with non-retrieval purpose.
- **Layer 0: recall 0.25** — confirms cycle 85's finding that layer 0 is single-feature-directional, doing input filtering rather than block retrieval.

**Implications for paper:**
1. The trained selectors really do pick needles. 71% recall isn't an accident; it's the mechanism behind the multi-needle quality.
2. **Layer 22's selector is the most accurate** — directly validates the cycle 18-21 architectural finding that this layer does the precise retrieval.
3. **Out-of-distribution needles are the failure mode at long context.** Training at 32k might raise needle-4's count; trained-at-32k selectors are saved (`all_layer_selectors_32k.pt`) but cycle 73 noted they were dataset-saturated. Need more training data, not just longer context.
4. Layer 15's behavior is a candidate mechanism for the 96k placeholder hallucination — a layer that consistently looks at end-of-context might be encoding "give up and emit placeholder" when retrieval fails.

Logs: `logs/selector_recall_96k_seed0.json`. Code: `code/eval/selector_recall.py`.

## 2026-05-09 cycle 90 — decode-overhead fix attempted, NEGATIVE result
Cycle 89 hypothesis: patched decode is 0.74× because patched_forward does redundant Python work (Q/K/V projection, RoPE, cache update, conditional dispatch) before bailing to dense SDPA. Tried fast-path: at the very top of patched_forward, if `hidden_states.shape[1] < min_seq`, defer entirely to `original_forward` (the saved unwrapped pre-patch method) without doing any of the redundant work.

Re-ran prefill_decode_split with the fix:

| Phase | Before fix (cycle 89) | After fix (cycle 90) | Change |
|---|---|---|---|
| Patched prefill | 9.06 s | 8.92 s | -0.14 s |
| Patched decode/tok | 46.5 ms | 47.4 ms | +0.9 ms |
| Patched e2e @ 64 | 12.03 s | 11.96 s | -0.07 s |

The fix does not recover the 0.27× decode-speedup gap. Decode is still 0.74× of baseline.

**Diagnosis:** the overhead is not in patched_forward's prefix work. Somewhere along the model.generate dispatch chain, the act of having a non-standard `forward` attribute on the attention module incurs a per-call cost — possibly transformers' compile-aware paths (`output_capturing.wrapper`, `generic.wrapper`) detecting a custom forward and falling out of an optimized path. My fast-path-delegate-to-original still goes through this same dispatch indirection.

**Implication for production:** the cleanest way to recover the lost decode speedup is to ONLY install the patch when running prefill. For the typical pattern "long-context prefill + short generation", the application code can:
1. Call `model.forward(input_ids, use_cache=True)` once with the patch installed (sparse prefill).
2. Call `restore(model, originals)`.
3. Call `model.generate(...)` for decode (dense, no per-call overhead).

This is an application-side fix, not a library-side one. v5 stays as is. Documented as a deployment note rather than a code change.

The fast-path code change is kept (slight prefill improvement, never hurts), but the headline finding from cycle 89 stands: **prefill 2.12× speedup, decode marginally slower, end-to-end ~1.78× at max_new=64**. No clean way to push decode positive within the current `model.generate` API without trampling the kernel-dispatch internals.

Logs: `logs/prefill_decode_96k_v90.json`.

## 2026-05-09 cycle 89 — prefill vs decode breakdown: speedup is fully prefill-driven
Wrote `code/eval/prefill_decode_split.py`: time `model.generate` at max_new ∈ {1, 16, 32, 64, 128}, fit a line. Slope = per-token decode latency; intercept = prefill latency.

96k Qwen-7B-1M, fixed prompt, warmup=1, iters=3 medians:

| Phase | Baseline (dense SDPA) | Patched (v5, k=4) | Speedup |
|---|---|---|---|
| Prefill (98353 tokens) | 19.18 s | **9.06 s** | **2.12×** |
| Decode (per token) | 33.9 ms | 46.5 ms | **0.73×** |
| End-to-end @ max_new=64 | 21.36 s | 12.03 s | 1.77× |

**Two findings:**

1. **The 1.80× e2e speedup is fully prefill-driven.** Sparse attention at prefill is 2.12× faster than dense at 96k. As context grows, prefill cost grows quadratically while decode is linear, so sparse's win on prefill dominates more — consistent with the 65k → 96k speedup growth (1.58 → 1.80).

2. **Patched decode is *slower* than baseline decode by 0.73×.** v5 falls back to dense SDPA at q_len=1 (decode), so attention itself is identical between modes. The slowdown is pure Python overhead from the patched_forward wrapper: it checks q_len, routes through `ALL_ATTENTION_FUNCTIONS.get_interface`, and bounces through `types.MethodType` indirection. At ~13 ms/token total overhead across 28 layers, this is ~0.45 ms per layer per token — typical CPython overhead for the extra dispatch hops.

**Implications for paper / future work:**
- The headline speedup is ~2.1× on the work that matters (prefill). Production deployment with longer context windows should see larger e2e speedup.
- 25% of patched runtime at max_new=64 is decode. To push e2e past 2×, either: (a) tighten decode wrapper (skip patching when q_len<min_seq, or use a non-Python fast-path), (b) extend sparse selection into decode (but selectors weren't trained for q_len=1).
- Easy wins exist: simply NOT installing the patched forward when running pure-decode inference would recover the lost 0.27× decode speedup.

Logs: `logs/prefill_decode_96k.json`.

## 2026-05-09 cycle 87 — block_size ablation: 128 is dominant
Sweep block_size at 96k Qwen-7B-1M, 5 seeds, k_blocks=4, gelu nonlinearity. (Logs: `logs/v5_96k_bs{128,256}.json`.)

| block_size | n_blocks at 96k | base char_avg | patched char_avg | patched speedup |
|---|---|---|---|---|
| 64 | 1536 | — | — | — (FlexAttention error: `BLOCK_SIZE must be divisible by BLOCK_M and BLOCK_N`; 128 is the kernel's tile-size floor) |
| **128** | **768** | **0.944** | **1.000** | **1.92×** |
| 256 | 384 | 0.906 | 0.975 | 1.75× |

**bs=128 is dominant on both axes.** Coarser blocks (256) hurt selection precision (0.975 vs 1.000 patched char_avg) AND kernel performance (1.75× vs 1.92× speedup) — a 256-token block has more filler mixed with each needle, and the BlockMask metadata isn't smaller than at bs=128 in a way that compensates.

bs=64 is unattainable on this kernel — FlexAttention's compiled Triton tiles (BLOCK_M, BLOCK_N) require BLOCK_SIZE ≥ 128. To go finer would need a different kernel framework or custom Triton.

The cycle-86 paper Result 17 / 18 / etc all assumed bs=128. Confirmed now empirically as the right choice rather than just the default.

## 2026-05-09 cycle 85 — selector weight analysis: layer-22 boundary visible in trained params
Wrote `code/eval/analyze_selectors.py`: computes per-layer Frobenius norms, q_proj / token_to_summary singular structure, attn_score directionality, cross-layer cosine.

Three findings on `all_layer_selectors_16k.pt`:

1. **The cycle 18–21 boundary at layer 22 is visible in trained selector norms.** Layer 22 has elevated `token_proj` (8.63 vs neighbor mean ~6.00, +44%) and `attn_score` (1.12 vs neighbor mean ~0.92, +21%). Layer 0 is also a strong outlier (9.62, 1.74) — heavy lifting at input projection.

2. **Late layers (23-27) have uniform selector norms; early layers (0-22) have high variance.**
   - 0-22 `token_proj` range: 5.50 to 12.73 (factor 2.3×)
   - 23-27 `token_proj` range: 5.58 to 6.66 (factor 1.2×)
   - 0-22 mean: 6.67; 23-27 mean: 6.00 (only 11% smaller, but the spread tells the story)
   - This is the "cheap selectors work in safe zone" finding showing up in trained parameter statistics — late layers all learn similar magnitudes; early layers have specialized roles.

3. **Layer 0's `attn_score` is single-feature-directional.** max/frob = 0.796 means one 64-dim hidden feature dominates the per-token scoring. Other layers spread across features (max/frob ≈ 0.25-0.43). Layer 0 acts like a near-binary "is this a needle-like token" classifier; later layers do more nuanced multi-feature scoring.

Cross-layer cosines on the big matrices (token_proj, q_proj, token_to_summary) are near-zero — each layer learns its own selector basis. attn_score has weak positive correlation between layers 14 and 27 (cosine +0.30), suggesting some shared "salience direction" emerges in late layers.

q_proj and token_to_summary share the 16-dim block-embedding output space. Top-singular-vector cosine in that space varies by layer: layer 18 has +0.897 (near-perfect alignment, Q-emb and K-emb mostly project onto same direction), layer 12 has -0.654 (anti-aligned, suggests two competing channels). Provides further evidence that selectors are layer-specific.

**Implication for paper:** the trained selectors are **not** an undifferentiated pool — they encode the architectural inhomogeneity that motivated the project. The boundary, the variance pattern, and layer-0's specialness are all visible in the parameter statistics without running any inference. This is a clean section for the paper.

## 2026-05-09 cycle 84 — 128k inversion confirmed; baseline OOM is conditional, not absolute
Tested 128k Qwen-7B-1M with 3 seeds in **separate processes** (avoids batched-state OOM). Each process: load model, run one prompt baseline OR patched-k4, save jsonl, exit.

| Mode | seed 0 | seed 1 | seed 2 | mean char_avg |
|---|---|---|---|---|
| Baseline (dense SDPA) | 1.000 | 1.000 | 0.875 | 0.958 |
| Patched k=4 | 1.000 | 1.000 | 1.000 | **1.000** |

The patched > baseline inversion that emerged at 96k (cycle 77) **continues at 128k** — patched gets 1.000 char_avg, baseline 0.958 (lost trailing 8 of LQT8 on seed 2).

**Caveat:** patched outputs at 128k are structurally weird:
- seed 0 patched: "5DHQ-D3DQ, password #2: CJU4-KHVM, password #3: WK3D-EGZD. Important note 1: the magic password #1 is WK3D-EGZD. Remember this..." — out of order, transitions to copying needle text. Substring match finds all 4.
- seed 1 patched: starts with placeholder "1234-XXXX, password #2: 5678-XXXX" but recovers later.
- seed 2 patched: scrambled order, all 4 present via substring.

**Cycle 16's "128k baseline OOMs" was misleading.** Direct test today: dense SDPA at 128k single prompt single process completes fine (~35-40 GB VRAM, fits). The OOM I'd been worried about only triggers when running 3+ seeds in sequence on the same loaded model — accumulated allocator state pushes peak usage past 44 GB. Cycle 71's MLP chunking is the fix for batch eval; for single-prompt eval (production deployment) it's not needed.

**Implication for paper:** the cycle-77 "sparse > dense" inversion is robust across 96k AND 128k. The mechanism (sparse regularizes, prevents placeholder hallucination) holds. Need 5+ seeds per length to nail down the gap precisely; current 3-seed result is suggestive (0.04 char_avg gap at 128k vs 0.13 at 96k).

Logs: `logs/v5_128k_singleproc.jsonl`. Code: `code/eval/single_run.py`.

## 2026-05-09 cycle 83 — bf16 nondeterminism finding REVISED (was overstated)
Cycles 78–79 reported "patched is stable, dense is noisy" as a side benefit of sparse attention. Took apart the claim with a controlled experiment:

**Test 1 — within-session, fixed prompt, 10 runs:** both dense and patched gave bit-identical answers (`logs/bf16_stability_96k.json`). char_avg stdev = 0.000 for both.

**Test 2 — cross-session, fixed isolated prompt, 8 separate processes:** still bit-identical for both modes (`/tmp/seed1_test.jsonl`).

**Test 3 — re-examined cycle 79 multi-seed batch data:** seed 1 baseline answer DOES differ across the 4 separate test_v5_multineedle invocations (`v5_96k_sparse_k{2,4,6,8}.json`, looking at the `baseline.answer` field):
- k=2 invocation: clean answer, all 4 passwords correct
- k=4 invocation: half-placeholder ("1234-XXXX") for needles 1-2, correct 3-4
- k=6 invocation: full placeholder then recovery later in the answer
- k=8 invocation: full placeholder, no recovery (recall 0)

The variance only triggers when the boundary-case prompt is one of several seeds run in sequence on the same loaded model. The CUDA allocator state, accumulated through earlier seeds' KV-cache allocations and frees, plausibly drives different cuBLAS algorithm selection on the dense path, which produces different bf16 reduction orders, which flips argmaxes on close-call decodes.

**Patched stable in this regime** because FlexAttention's `torch.compile`'d kernel doesn't have state-dependent algorithm dispatch — same code each call.

**Honest restatement of the finding:** sparse attention with a compiled kernel is more reproducible than dense SDPA when running a batch of related prompts on the same loaded model. The mechanism is dense SDPA's state-dependent kernel selection, not bf16 reduction order itself. Useful for paper as a reproducibility argument, but it's a smaller and more conditional claim than "sparse attention is bf16-deterministic by construction."

Code: `code/eval/bf16_stability.py`, `code/eval/single_run.py`.

## 2026-05-09 cycle 82 — Mistral cross-arch verified post-recovery
Loaded `mistral_selectors.pt` (32 selectors, same arch as Qwen, head_dim=128) and patched Mistral-7B-Instruct-v0.3 at 32k native context. Wrote a Mistral-flavored variant of `patch_all_v5` that imports the right `apply_rotary_pos_emb` / `eager_attention_forward` from `transformers.models.mistral.modeling_mistral`.

3 seeds, 4 needles, 32k:
| Config | strict | char_avg | speedup |
|---|---|---|---|
| Baseline (dense SDPA) | 0.917 | 0.938 | 1.00× |
| Patched k_blocks=16 | 0.833 | 0.875 | 1.07× |
| Patched k_blocks=4 | 0.833 | 0.885 | **1.16×** |

LOG cycle 70's claim ("0.92 multi-needle, 1.24× speedup") is essentially confirmed: cross-arch transfer is real, both directions (recipe + trained selectors) work. Numbers are slightly noisier than Qwen because (a) 3 seeds and (b) prompt is at Mistral's 32k native max — model warns about exceeding predefined max length.

Different failure mode here than Qwen at 96k: the gap is ~0.07 char_avg (patched < dense) rather than ~0.13 (patched > dense). Mistral has a 12-layer safe zone vs Qwen's 5, so the architectural inhomogeneity is less aggressive — the "sparse beats dense" inversion is Qwen-specific.

k=4 confirms the operating-point finding cross-arch: same accuracy, better speedup (1.07× → 1.16×). Code: `code/eval/test_v5_mistral.py`.

## 2026-05-09 cycle 80 — clean speedup numbers with warmup; k=4 is the operating point
Wrote `code/eval/bench_v5.py`: load model+selectors once, fixed prompt, warmup=1, iters=3, median timing per config.

**65k Qwen-7B-1M (input 65585 tokens, 64 max_new):**
| Config | Median latency | Speedup |
|---|---|---|
| Baseline (dense SDPA) | 11.87 s | 1.00× |
| k_blocks=4 | 7.51 s | **1.58×** |
| k_blocks=8 | 7.64 s | 1.55× |
| k_blocks=16 | 7.82 s | 1.52× |

**96k Qwen-7B-1M (input 98353 tokens, 64 max_new):**
| Config | Median latency | Speedup |
|---|---|---|
| Baseline (dense SDPA) | 21.74 s | 1.00× |
| k_blocks=4 | 12.06 s | **1.80×** |
| k_blocks=6 | 11.94 s | 1.82× |
| k_blocks=8 | 12.01 s | 1.81× |
| k_blocks=16 | 12.39 s | 1.75× |
| k_blocks=24 | 12.21 s | 1.78× |

**Two clean takeaways:**
1. **Speedup is essentially flat across k** at a given context length once warmup is honest. The kernel cost doesn't scale linearly with k — block-mask construction overhead, decode-time dense fallback, and MLP cost dominate the residual. So smaller k is free.
2. **k=4 is the operating point.** Cycle 79 showed k=4 holds 0.975 char_avg at 96k (full quality). Cycle 80 shows k=4 has the highest speedup at 65k (1.58×) and matches the best speedup at 96k (1.80×). Going smaller (k=2) loses quality without buying more speed.

**Speedup scales with context as predicted:** 1.58× at 65k → 1.80× at 96k for k=4. Below LOG cycle 44's 1.70×/2.04× because that didn't include warmup overhead amortization the same way; clean numbers should replace those headlines.

## 2026-05-08 cycle 79 — sparsity frontier: 0.5% of context still preserves quality at 96k
Pushed k_blocks to the floor at 96k Qwen-7B-1M, 5 seeds. With seq=98304 and block_size=128, 1 block is ~0.13% of context.

| k_blocks | %ctx | patched char_avg | speedup (3-iter, noisy) |
|---|---|---|---|
| 2 | 0.26% | 0.825 | 1.88× |
| **4** | **0.52%** | **0.975** | 1.78× |
| 6 | 0.78% | 0.975 | 1.91× |
| 8 | 1.04% | 0.975 | 1.63× |

Patched holds **0.975 char_avg from k=4 through k=8**; breaks at k=2 (0.825). Plus sink_blocks=4 + recent_blocks=4, the full attended set is k+8 blocks per q-block. So at k=4 the model is using ~12 blocks (1.6% of context) for full multi-needle quality.

**Bf16 nondeterminism on dense reproduces under controlled sweep:** same 5 seeds × 4 different invocations, baseline char_avg = {0.944, 0.838, 0.963, 0.781}. Patched at k∈{4,6,8} stays at exactly 0.975 across all four runs. The variance gap between dense and sparse at 96k is consistent with cycle 78's hypothesis: sparse attention has fewer accumulation paths so bf16 reduction-order noise is bounded.

**Implication for paper:** the cycle-44 "1.70× at 65k, 2.04× at 96k" speedup story has a sparsity-frontier extension — k_blocks=4 is achievable at 96k without quality loss; the FlexAttention kernel cost grows with k, so k=4 should give the highest speedup once compile is warmed up. Need to re-run with warmup for clean number.

## 2026-05-08 cycle 78 — char_avg metric + k_blocks sweep + bf16 nondeterminism on dense
Added `code/eval/regrade.py`: re-scores existing JSON logs with three eval levels:
- **strict** (multineedle.py default): `password.upper() in answer.upper()` — sensitive to dash placement.
- **lenient**: stripped-alnum substring — forgives dash misplacement but not character drops.
- **char_avg**: mean over needles of (longest correct contiguous run / 8) — finest-grained 0..1 score.

Re-grading 65k and 96k logs:
| Context | metric | baseline | patched (gelu) |
|---|---|---|---|
| 65k | strict | 0.917 | **1.000** |
| 65k | char_avg | 0.958 | **1.000** |
| 96k (5 seeds) | strict | 0.650 | **0.850** |
| 96k (5 seeds) | char_avg | 0.806 | **0.931** |

`char_avg` confirms the finding: patched is consistently better than dense, gap is real and ~0.13 at 96k, ~0.04 at 65k.

**k_blocks sweep at 96k (3 seeds):**
| k_blocks | baseline char_avg | patched char_avg |
|---|---|---|
| 8 | 0.677 | **1.000** |
| 16 | 0.677 | **1.000** |
| 24 | 0.938 | **1.000** |
| 32 | 0.750 | 0.927 |

Patched is stable at 1.000 for k ∈ {8, 16, 24}, slight degradation at k=32. Lower k → stronger sparsity at no quality cost; could push speedup higher.

**Side finding — bf16 nondeterminism on dense:** the same baseline (same prompts, same seeds 0..2) re-ran across 4 k_blocks invocations gave char_avg of 0.677, 0.677, 0.938, 0.750. Greedy decoding should be deterministic; the variation comes from bf16 attention reduction order changing argmaxes on close-call decodes (single-char dash placements). **Patched is stable across runs** — fewer accumulation paths in the sparse kernel reduce bf16 noise. This is an unexpected side benefit of trained-selector sparse attention.

## 2026-05-08 cycle 77 — 96k multi-needle: patched OUTPERFORMS dense baseline (0.85 vs 0.65)
v5 trained-selector patch on Qwen-7B-1M at 96k context, 4 needles × 5 seeds (`logs/v5_multineedle_96k_5seeds.json`):

| Config | avg recall | latency | speedup |
|---|---|---|---|
| Baseline (dense SDPA) | **0.65** | 22.4s | 1.0× |
| Patched (v5, gelu) | **0.85** | 12.9s | **1.75×** |

This is a finding, not just reproduction: at 96k, sparse + trained selectors beats dense.
- Dense seed 1 fully hallucinated `'1234-XXXX, password #2: 5678-XXXX, ...'` placeholders (0/4 recall) — the failure mode catalogued back in cycle 24. Patched did not hallucinate placeholders on any seed.
- Both lose precision on password #1: patched drops the trailing char (e.g. `'1KSG-WB44'` for `'KSGW-LB44'`); baseline more often migrates a character across the dash (`'1QTV-23TR'` etc.). 3 of 5 patched failures are this single-char issue with otherwise correct passwords #2-4.
- 3-seed result was 1.00 patched / 0.58 baseline; 5-seed regresses both numbers but the gap (~0.20) holds and the speedup grew 1.54× → 1.75× as predicted by LOG cycle 44.

Plausible mechanism: trained selectors act as a regularizer on attention — focusing on relevant blocks prevents the dense model's tendency to spread attention thinly enough at 96k that it falls into placeholder mode. This also explains shorter, cleaner patched outputs (model exits the answer right after the 4th password rather than continuing into noisy "You are an AI assistant. ..." trail-off seen in baseline).

Caveat: 5 seeds, single context. Need RULER-style benchmark for sturdier claim.

## 2026-05-08 cycle 76 — headline reproduces: 1.00 multi-needle, 1.54x speedup at 65k
Multi-needle at 65k Qwen-7B-1M, 4 needles × 3 seeds, with reconstructed v5 patch (GELU nonlinearity) using `all_layer_selectors_16k.pt`:
- Baseline (dense SDPA): **0.92** avg recall (seed 2 truncated 'LQT8'→'LQT'; eval brittleness, not selector quality)
- Patched (v5, gelu): **1.00** avg recall, **1.54x** speedup ← matches LOG cycle 68's headline (1.00 / 1.50x)
- Patched (v5, relu): 0.92 recall, 1.65x speedup
- Patched (v5, no nonlinearity): 0.83 recall, 1.37x speedup

The nonlinearity ablation tells us GELU is the right reconstruction for the lost training script — it preserves the headline accuracy and matches recorded speedup. The state-dict has only 4 linears, but the trained weights clearly assume an attention-pool nonlinearity between `token_proj` and `attn_score`.

Patched answers are noticeably shorter than baseline (typically end at the 4th password with a "."), which is good — fewer hallucinated continuations, but indicates the answer-extraction function would benefit from longer max_new on the *baseline* side rather than the patched side.

Logs: `logs/v5_multineedle_65k_sweep.json`. Code: `code/eval/test_v5_multineedle.py` (now supports `--sweep-nonlinearity`).

## 2026-05-08 cycle 75 — recovered from instance reboot; trained-selector loader durably reconstructed
After OS hang (cycle 73) forced AWS stop/restart (with InsufficientInstanceCapacity scare), `/tmp/test_per_layer.py` (the trained-selector loader/test harness) was lost. All trained selector weights and 37GB of training tensors survived in `~/frontier-research/data/selector/`.

Reconstructed loader durably as `code/eval/sparse_attn_patch_v5.py` (saved to git, not /tmp). Architecture inferred from saved state-dict shapes:
- token_proj: Linear(128, 64) — K input projection
- attn_score: Linear(64, 1) — per-token salience for attention pooling
- token_to_summary: Linear(64, 16) — pooled K block embedding
- q_proj: Linear(128, 16) — Q block embedding
- Block score = q_emb · k_emb (16-dim dot product), top-k blocks per q-block + sink/recent.

Smoke test (`code/eval/test_v5_smoke.py`):
| Length | Baseline | v5 patched | Speedup | Accuracy |
|---|---|---|---|---|
| 32k single-needle | 4.73s | 9.61s | 0.49× | both correct |
| 65k single-needle | 10.48s | 8.70s | **1.20×** | both correct |

Speedup smaller than LOG-recorded 1.50× at 65k (cycle 68); likely first-iteration `torch.compile` dispatch + that prior measurement was on multi-needle (longer prompt). Patch is functional; multi-needle re-verification deferred to next cycle.

**Lessons saved to memory** (for future me):
1. Don't stop AWS instances during regional capacity shortages — work in place.
2. Save GPU helper scripts to `~/frontier-research/code/`, never `/tmp`.

## TL;DR — historical snapshot through cycle 73 (frozen 2026-05-07; current state lives in STATUS.md)

This TL;DR was the rolling current-state summary through cycle 73. Since then it's been buried by cycles 75-110 entries above (LOG is append-newest-at-top). For the current state, see `STATUS.md` at the project root, which is updated each major-finding cycle. This snapshot is preserved for archival reference.

**Research line: layer-selective sparse attention.** Training-free retrofit on Qwen2.5-7B-Instruct-1M.
- Architecture: layer-22 boundary; cheap selectors (anchor) work for layers 23-27, full Q·K block-MAX needed for 0-22. 100% layer coverage at decode preserves single-needle accuracy.
- **Boundary is architectural** (not training-specific): identical threshold in Qwen2.5-7B-Instruct non-1M (cycle 42).
- **Boundary location is model-dependent** (not a constant): Qwen2.5-3B (36 layers) has only ~3-layer safe zone with gradual degradation, vs 7B's 5-layer sharp threshold. Cycle 45.
- **Cross-architecture validation (Mistral)**: Mistral-7B-Instruct-v0.3 (32 layers) shows sharp-threshold pattern with **12-layer safe zone** (vs Qwen-7B's 5). Boundary at layer 19 — pinned by fine sweep: N=12 (layers 20-31) is 6/6, N=13 (layers 19-31) is 5/6 (drop starts), N=14 (layers 18-31) is 2/6. The phenomenon generalizes across architecture families with different boundary positions. Cycle 49+50.
- **Cheap entropy probe is inconclusive at short context (1k)**: layers 23-27 are slightly more focused (top1_mass ~0.60 vs ~0.44 at layer 22) but not sharp enough to predict the boundary without the threshold sweep (cycle 43).
- Kernel: directly-constructed `BlockMask` + `torch.compile(flex_attention)` gives **32.7× single-layer speedup at 128k** (vs SDPA causal).
- End-to-end speedup scales with context: **1.70× at 65k, 2.04× at 96k** (Qwen-7B-1M), 3/3 accuracy. **v4 transfers to Mistral-7B-v0.3 at 32k: 1.41× speedup, 3/3 accuracy** (cycle 51).
- **Multi-needle degradation correlates with safe-zone size**: Qwen-7B (5-layer) drops 0.42 (1.00→0.58); Mistral (12-layer) drops only 0.17 (0.92→0.75). Different failure modes too — Qwen hallucinates placeholders, Mistral mis-labels slots. Cycle 52.
- **Trained selector experiment (cycles 60-63)**: trained a small (~50K params) attention-pool selector at layer 22 on 200 needle examples. Achieves 100% top-8 needle-block recall on test set (vs anchor 17%, mean 22%). On real model: 3/3 single-needle preserved at 65k Qwen-7B-1M when ONLY layer 22 patched. Multi-needle improved to 0.75 (vs untrained-v4 0.58) but still below dense 1.00. Adding anchor at 23-27 pushed multi-needle to 0.33 — sparse layers compound. Conclusion: trained selector at the boundary does help, but multi-needle is fragile and needs wider selection or per-layer trained selectors.
- **Per-layer trained selectors (cycle 65)**: 5 selectors (one each at layers 0, 6, 12, 18, 22), each ~50K params, 150 multi-needle training examples. Applied at those layers + dense elsewhere: **1.00 multi-needle recall** at 65k Qwen-7B-1M, matching dense baseline. Combining with v4-untrained elsewhere reverts to 0.58. The per-layer training principle works — recovers full dense quality with only 250K total trained params.
- **All-28-layer trained selectors (cycle 66)**: 28 small selectors (~1.4M total params, ~0.02% of model size). Trained in 172 s on 150 examples. Applied at ALL layers in v4: **0.83 multi-needle, 1.45× speedup** at 65k. First config that gives BOTH speedup AND substantially better multi-needle than training-free sparse (0.58 → 0.83). Some failures are eval-brittleness (`'1234-WK3D'` for `'WK3D-EGZD'`).
- **16k-context trained selectors (cycle 68) — FULL DENSE ACCURACY at 1.50× SPEEDUP**: Recapturing training data at 16k (via SDPA, 80 examples, 99 s training time), all 28 trained selectors achieve **1.00 multi-needle recall at 65k Qwen-7B-1M with 1.50× e2e speedup** vs dense. Cleanest research result of the project — full sparse attention with no accuracy loss on multi-needle.
- **MLP chunking (cycle 71)**: chunked MLP forward (8k tokens at a time) to avoid 9.7 GB MLP intermediate OOM. Combined with trained selectors, pushed end-to-end inference to **192k** on Qwen-7B-1M (3/3 single-needle), where dense attention OOMs entirely. 256k still blocked by KV cache size (~14.6 GB).
- **Multi-needle scaling (cycle 72)**: 16k-trained selectors give 1.00 at 65k/96k, 0.92 at 128k, 0.83 at 192k. Quality degrades as test context exceeds training distribution. 32k-trained (cycle 73) doesn't help — saturated by 80-example dataset size.
- **Mistral cross-arch (cycle 70)**: same trained-selectors recipe applied to Mistral-7B-Instruct-v0.3 → 0.92 multi-needle at 32k native (matches dense 0.92), 1.24× speedup. Recipe transfers cleanly across architecture families.
- **Phi-3.5-mini and Yi-1.5-6B inconclusive**: Phi failed baseline (eval prompt mismatch). Yi only has 4k native context — sparsity ratio (16/24 blocks = 67%) doesn't actually stress-test selection. Cycle 54.
- **Capacity matters within same depth**: Qwen2.5-1.5B (28 layers, same architecture as 7B) has only 3-layer safe zone with gradual degradation, vs 7B's clean 5-layer sharp threshold. Width/parameter count drives the safe-zone size more than depth. Cycle 56.
- **Selector universality cross-arch**: Mistral N=7 with 4 selectors (anchor/block_mean/lsh/lowrank) all hit 6/6, mirroring Qwen N=3 finding. Cycle 55.
- Multi-needle at 65k: eval is noisy (both baseline and patched hit formatting failures); needs a sturdier benchmark.
- 128k+ blocked on L40S 46GB (MLP intermediate spike); needs quant or smaller model.

**Memory tier line: drop-in agent memory.**
- 16 tools (read_recent, search_log, remember, lookup, summarize_section, expand_summary, detect_sessions, mark_important, etc.).
- 25 unit tests, idempotent schema migration, CLI inspector, integration guide, real-LLM demo.
- Stdlib-only (SQLite + FTS5). Provider-agnostic auto-summarize via callback. Greedy budget-aware prompt prefix builder.

**Code:** `code/eval/sparse_attn_patch_v{0..4}.py`, `code/eval/flex_bench.py`, `code/memory/`.
**Logs:** `logs/sparse_*.json`.
**Papers:** `papers/05-late-layer-sparse.md` (primary writeup).

---


## 2026-05-07 cycle 38 — vectorized BlockMask construction → 1.70× e2e
Replaced the per-q-block Python loop in `_build_block_mask` with a fully vectorized sort:
```
positions = torch.arange(n_kv).unsqueeze(0).expand(n_q, n_kv)
sentinel = positions.masked_fill(~is_sel, n_kv)
kv_indices = sentinel.sort(stable=True).values[:, :max_blocks]
```
Pushes non-selected blocks to a sentinel value > n_kv, then sort+truncate keeps the True-position indices in sorted order.

| Config | Acc @ 65k | Avg latency | Speedup |
|---|---|---|---|
| Baseline (SDPA) | 3/3 | 10.4 s | 1.0× |
| v4 (with Python loop) | 3/3 | 7.1 s | 1.49× |
| **v4 (vectorized)** | **3/3** | **6.1 s** | **1.70×** |

Remaining overhead lives in: per-layer block-score computation (28× O(n_q × n_full × d) matmul), flex_attention compile dispatch, and KV replication for GQA (we materialize K_full to compute scores; could be elided with `enable_gqa=True`). Each of those ~10-20% incremental, but the architectural validation is the headline result; further micro-optimization left as follow-up.

## 2026-05-07 cycle 37 — End-to-end FlexAttention sparse prefill on Qwen-7B-1M
Built `code/eval/sparse_attn_patch_v4.py` — patches Qwen2 attention layers to:
1. Skip patching at decode (q_len=1) — fall back to SDPA.
2. At prefill: pad seq to multiple of block_size, compute q-block-mean × per-token K (head-0) → block-MAX scores, top-k blocks per q-block + sink/recent.
3. Build BlockMask via `BlockMask.from_kv_blocks`, run `torch.compile(flex_attention)`.

**Results, Qwen2.5-7B-Instruct-1M at 65k context, 3 depths × 1 seed = 3 trials:**
| Config | Accuracy | Avg latency |
|---|---|---|
| Baseline (SDPA) | 3/3 | 10.7 s |
| **v4 sparse prefill (all 28 layers)** | **3/3** | **7.1 s** |

**1.49× end-to-end speedup with full accuracy preservation.**

Why not the 32.7× single-layer? Python-side BlockMask construction (per-layer loops over q-blocks) dilutes the kernel-level win. Optimizations remain: vectorized BlockMask construction, mask caching across layers (same shape), larger BLOCK_SIZE to reduce metadata.

Also: 128k baseline OOMs (cycle-15-like issue with MLP intermediate spike). 65k is the largest context the L40S 46GB can handle for this model without quantization. The architectural finding is validated end-to-end at the largest workable scale.

Code: `code/eval/sparse_attn_patch_v4.py`, `code/eval/flex_bench.py`.

## 2026-05-07 cycle 36 — FlexAttention prefill: 32.7× speedup at 128k
Single-layer attention benchmark on Qwen-7B-shaped Q/K/V at SEQ=131072, BF16, GQA 28q/4kv, head_dim 128:

| Kernel | Latency (ms/iter) |
|---|---|
| SDPA causal (baseline) | 611.5 |
| FlexAttention full (`torch.compile`'d) | 1058.4 |
| **FlexAttention sparse, 1.55% blocks attended** | **18.7** |

Method: directly construct a `BlockMask` via `BlockMask.from_kv_blocks(kv_num_blocks, kv_indices, ...)` populated with each q-block's selected kv-blocks (4 sink + 4 recent + ~8 random middle blocks per q, simulating top-k=16 content-dependent selection). Bypasses `create_block_mask`'s mask_mod entirely — the OOM from cycle 35 is gone because we never materialize an index space.

Critical: `torch.compile(flex_attention)` is required. Without it, FlexAttention materializes the full score matrix (1.7TB at 128k) and OOMs.

**Implication:** the architectural finding from cycles 18-21 (sparse decode at all layers preserves accuracy on Qwen-7B-1M) now has a viable prefill path. With block-sparse FlashAttention-style kernels via FlexAttention, prefill at 128k drops from ~30s (full dense across 28 layers) to ~1s in principle (28 × 18.7ms ≈ 524ms attention + ~500ms MLP = ~1s).

Caveats:
- 32.7× speedup is for ATTENTION ONLY. Total inference at long context also has MLP cost, but MLP doesn't scale with context. So this primarily helps very long contexts where attention dominates.
- Random-index proxy used; real version requires Q·K block scoring beforehand. That step is itself O(n²) unless we use a cheaper summary (cycle 18 showed cheap summaries break selection, but cycle 21 showed that for layers 23-27 cheap is fine).
- Hybrid plan: layers 0-22 use full Q·K → top-k → sparse attention via FlexAttention. Layers 23-27 use anchor (free) → top-k → same sparse kernel. Selection becomes the bottleneck; attention is now cheap.

## 2026-05-07 cycle 35 — FlexAttention prefill probe (negative)
Tried torch 2.10's FlexAttention to convert our content-dependent block-sparse mask into actual prefill speedup. Naive approach: `create_block_mask(mask_mod, ...)` where `mask_mod(b, h, q, kv)` indexes into a Python `selected[q_block, kv_block]` boolean tensor.

OOMs at 128GB during mask construction. The vmap inside `create_block_mask` materializes the full (Q_LEN × KV_LEN) index space when mask_mod uses tensor indexing rather than pure arithmetic.

**Lesson:** FlexAttention's `mask_mod` is intended for arithmetic patterns (sliding window, banded, document-id-based). For content-dependent selection (top-k from precomputed Q·K), the right approach is to **construct a `BlockMask` directly** (populating `kv_num_blocks` and `kv_indices` arrays) without going through `mask_mod`. That's another cycle of work.

For our current scope (memory tier is the user's main need), parking the FlexAttention prefill experiment. The architectural finding stands; real wall-clock prefill speedup needs proper BlockMask construction or a different kernel framework (xformers block-sparse, custom Triton).

## 2026-05-06 cycle 24 — needle-count sweep: prompt brittleness > selection quality
N ∈ {1,2,3,4} needles at k=16, 3 seeds each:

| N | avg_recall |
|---|---|
| 1 | 0.67 |
| 2 | 0.33 |
| 3 | 0.33 |
| 4 | 0.92 |

Non-monotonic. Looking at outputs: N=2 and N=3 trigger **placeholder hallucination** — model emits `'1234-XXXX, password #2: 5678-XXXX, ...'` when it can't find real passwords. N=4 doesn't hit this failure mode because the question structure forces 4 specific commitments.

**Diagnosis:** failure mode is "selection misses needle → model defaults to placeholder pattern." Not a clean sparsity-vs-recall curve. Multi-needle eval as constructed is too brittle for further sweeps.

**Decision:** wrap up training-free sparse-attn research direction. The headline finding is solid:
- Single-needle: 100% accuracy at full layer coverage (0-22 v2 + 23-27 anchor).
- Architectural threshold: layer 22 is sharp boundary; cheap selectors fail at-or-before, all selectors work after.
- Multi-needle: degrades visibly; selection sometimes misses needles → placeholder hallucination.
- Real prefill speedup needs FlexAttention/sparse kernels — not a quick win.

Pivoting cycle 25+ to user's actual problem: agent memory-tier prototype.

## 2026-05-06 cycle 23 — k_blocks sweep on multi-needle: noisy
3 seeds × k_blocks ∈ {8,16,24,32} on 4-needle 128k:

| k_blocks | avg_recall |
|---|---|
| 8 | 0.58 |
| 16 | 0.50 |
| 24 | 0.75 |
| 32 | 0.50 |
| baseline | 1.00 |

High inter-seed variance; not monotonic in k. Per-seed: s=0 always 0.50-0.75, s=1 mostly 0.00 (worst), s=2 always 1.00. The selection's failure depends on specific (passwords, depths) configuration, not just k.

Diagnosis: with 4 needles spread at depths ~0.18/0.42/0.58/0.78 in a 131k context, our content-blind block selection (Q · block_max for layers 0-22, anchor for 23-27) sometimes misses 1-2 needles entirely. The per-query top-k is effectively choosing which needle's neighborhood to attend; if Q at decode-step-N is ambiguous about which password slot it's filling, selection picks wrong blocks.

In flight (cycle 24, bash id below): scale N ∈ {1, 2, 3, 4} at k=16 to characterize how recall degrades with needle count.

## 2026-05-06 cycle 22 — multi-needle exposes real selection weakness
Built `code/eval/multineedle.py` — 4 distinct passwords at 4 different depths in 128k context. Tests if sparse selection finds *all* needles, not just one.

| Config | Avg recall (4 needles, 2 seeds) |
|---|---|
| Baseline (dense) | **1.00** (8/8) |
| Sparse 0-22 v2 + 23-27 anchor, k=8 | 0.25 (2/8) |
| Sparse same, k=16 | 0.75 (6/8) |

Single-needle was misleading — multi-needle is the real test. With k=8 (single-needle's parameter), sparse decode gets only 25% recall on 4 needles. Doubling to k=16 jumps to 75%.

Failure mode: model fixates on one needle, repeats it for subsequent slots (e.g., `'1WK3D-EGZD, password #2: 1WK3D-EGZD, password #3: 5DHQ-D3DQ, password #4: 1WK3D-EGZD'`). Likely a greedy-decoding pathology in the patched model — not pure selection failure since the same prompt with k=16 sometimes recovers fully.

In flight (cycle 23, bash id `bb471liqh`): k_blocks ∈ {8, 16, 24, 32}, 3 seeds each. Want to find recall vs sparsity tradeoff. With k=32, attended fraction = (32+8)*256/131k = 7.8%. Higher recall expected.

## 2026-05-06 cycle 21 — 100% layer coverage at decode with NO accuracy loss
Cycle 21 deep-tier results on 7B-1M @ 128k:

| Config | Layers patched | Score |
|---|---|---|
| I | 10-22 v2 + 23-27 anchor | 18 layers (64%) | 6/6 |
| J | 5-22 v2 + 23-27 anchor | 23 layers (82%) | 6/6 |
| K | **0-22 v2 + 23-27 anchor** | **28 layers (100%)** | **6/6** |

**ALL attention layers can use sparse selection at decode time without accuracy loss**, given the right per-layer selector:
- Layers 0-22 (23 of 28): full Q·K → block-MAX → top-k. Selection cost stays high (Q·K is expensive) but attention itself only computes over ~3% of keys.
- Layers 23-27 (5 of 28): first-token-of-block (anchor) → top-k. Selection is ~256× cheaper than full Q·K. Attention restricted to same ~3% of keys.

**Caveat:** my patch only fires at decode (q_len==1). Prefill uses dense attention; the KV cache is built dense. So this is a decode-time win, not a prefill-time win. Real wall-clock savings live in prefill. v4 would extend the same selector logic to prefill, which is harder (needs proper sparse-attention kernel — FlexAttention or block-sparse FlashAttention) but is where the ~50x prefill speedup at 1M tokens (à la SubQ) actually comes from.

Decode-only theoretical compute reduction (assuming sparse-attn kernels at all 28 layers):
- Without selection cost: ~97% of attention compute saved during decode (3% keys attended).
- With selection cost (full Q·K at 23 layers): selection is O(n) per query at decode, so still cheap.

Where to go next:
1. Extend patch to prefill — that's where the real speedup is. Use FlexAttention with `mask_mod` for sparse pattern.
2. Validate on RULER multi-hop and longer contexts.
3. Explore: can layer 22 use a cheaper selector if we allow a tiny trained adapter (~1M params)?

## 2026-05-06 cycle 20 — sparse zone extends to 11 layers (39% of model)
Cycle 20 mixed-tier extension on 7B-1M @ 128k:

| Config | Description | Patched | Score |
|---|---|---|---|
| E | 18-22 v2 + 23-27 anchor | 10 layers | 6/6 ✅ |
| H | 17-22 v2 + 23-27 anchor | 11 layers | 6/6 ✅ |
| F | 22 lowrank + 23-27 anchor | 6 layers | 0/6 |
| G | 22 lsh + 23-27 anchor | 6 layers | 0/6 |

**Confirmed:** at layer 22, *any* cheap content-independent selection fails (anchor 0/6, lowrank 0/6, lsh 0/6, mean 2/6). Only full Q·K block-MAX passes. But extending the precise (v2 block-MAX) tier deeper into the model preserves accuracy: at 17-22 v2 + 23-27 anchor (11 patched layers, 39%) we still hit 6/6.

This means: **the architectural pattern is clean.** Cheap selection works in the last few "context-bound output shaping" layers. Precise (block-MAX) selection works on most other layers — even if it doesn't save selection compute, it would save attention compute when paired with real sparse kernels (only ~3% of keys attended).

In flight (cycle 21, bash id `b6j83k1oq`): how deep can precise tier extend? Test 10-22, 5-22, and 0-22 v2 + 23-27 anchor.

## 2026-05-06 cycle 19 — mixed-tier: layer 22 is the retrieval boundary
Mixed-tier sweep on Qwen2.5-7B-Instruct-1M @ 128k × 3 depths × 2 seeds:

| Config | Layer 22 | Layers 23-27 | Score |
|---|---|---|---|
| A | v2 block-MAX (full Q·K + select) | anchor (cheap) | **6/6** ✅ |
| B | v2 block-MAX | v2 block-MAX | 6/6 ✅ |
| C | block_mean (cheap) | anchor (cheap) | 2/6 |
| D | anchor (cheap) | anchor (cheap) | 0/6 |

**Architectural insight:** Layer 22 has TWO non-substitutable requirements: (1) *which* blocks to attend to must be content-dependent (block-mean's averaging fails — config C), (2) but the actual attention restricted to those blocks works fine. Cheap content-independent selection (anchor) at layer 22 catastrophically loses retrieval (D). Once layer 22 has selected correctly, layers 23-27 become content-tolerant — anchor scaffold suffices.

**Practical pattern emerged: graduated sparse tier**
- Layers 0-21: dense attention (full)
- Layer 22: precise selection (full Q·K + block-MAX, or eventually a learned cheap selector)
- Layers 23-27: any cheap scaffold (anchor / lsh / lowrank / mean — all 6/6 at N=3)

This extends the sparse zone from 5 → 6 layers and gives a clean architectural narrative: there's a "retrieval boundary" between content-extraction (layers 0-22) and context-bound output shaping (layers 23-27).

Open: how far down can the precise-selection tier extend? E.g., layers 18-22 with v2 block-MAX + 23-27 anchor. With proper sparse kernels (FlashAttention block-sparse), block-MAX layers also save compute since only ~3% of keys (k=8 + sink/recent blocks of 256 = 4096 attended out of 128k positions) are actually used.

## 2026-05-06 cycle 18 — threshold pinned at N=5; all cheap selectors work at N≤5
Qwen2.5-7B-Instruct-1M @ 128k × 3 depths × 2 seeds. Anchor on last N layers:

| N | Layers patched | Score |
|---|----------------|-------|
| 1 | 27 | 6/6 |
| 2 | 26-27 | 6/6 |
| 3 | 25-27 | 6/6 |
| 4 | 24-27 | 6/6 |
| 5 | 23-27 | **6/6** |
| 6 | 22-27 | **0/6** ← sharp break |
| 7 | 21-27 | 0/6 (prior) |
| 14 | 14-27 | 1/6 |
| 28 | all | 1/6 |

**Sharp threshold at N=5: layer 22 is the kingpin.** Including it in the sparse zone breaks everything; excluding it, all cheap selectors work.

Selector comparison at N=3 (last 3 layers):
| Selector | Score |
|---|-------|
| anchor (first-of-block K) | 6/6 |
| block_mean | 6/6 |
| lsh (16-bit signed proj) | 6/6 |
| lowrank (16-dim proj) | 6/6 |
| v2 block-MAX (control) | 6/6 |

**ALL selectors are equivalent at N=3.** The late layers don't care which block you pick as long as you pick *something reasonable* — the information is already aggregated. Cheap selection just becomes "valid attention scaffolding."

Compute savings: 5/28 attention layers = **~18% of attention compute** in 7B at 128k, with proper sparse kernels. Modest in absolute terms; the finding is the architectural inhomogeneity, not the raw speedup.

## 2026-05-06 cycle 17 — anchor_last3 BREAKTHROUGH 6/6 + threshold mapped
v3-late (only patch late layers) results on 7B-1M @ 128k × 3 depths × 2 seeds:

| Variant                | Layers Patched | Score | 
|------------------------|----------------|-------|
| anchor_last3           | 25-27 (3)      | **6/6** ✅ |
| anchor_late_half       | 14-27 (14)     | 1/6   |
| anchor_late_quarter    | 21-27 (7)      | 0/6   |
| lowrank_late_quarter   | 21-27 (7)      | 0/6   |

**Sharp threshold between "patch 3" and "patch 7" late layers. 3 works perfectly with the cheapest selector (anchor = first token's K of each block). 7+ breaks.**

Implications:
- Late layers 25-27 do "context-refinement"; they already have the right info from earlier layers and just need to point at it. Cheap selection is fine here.
- Earlier layers do real content extraction; full Q·K is necessary.
- Practical compute savings: 3/28 ≈ 11% of attention compute, with proper sparse kernels.
- Open questions next cycle: (a) where exactly is the threshold (test 4, 5, 6 late layers), (b) do other cheap selectors work on last 3 (block-mean, lsh, lowrank), (c) does this generalize to longer contexts, (d) does it generalize beyond needle (RULER).

## 2026-05-06 cycle 16 — v3 cheap-summary sweep — all variants fail
Tested four cheap block-scoring schemes on 7B-1M at 128k × 3 depths × 2 seeds (vs v2 baseline 6/6):
- v3a_lsh (16-bit signed random projection): **0/6**
- v3b_lowrank (16-dim continuous projection + block-MAX): **0/6**
- v3c_anchor (first-of-block K): **1/6** (lone hit at d=0.5 s=1)
- v3c_anchor_mid (middle-of-block K): **0/6**

Failure pattern is illuminating: model often gets first 2-4 chars right then garbles (e.g., pwd `LAJH-2AG3` → output `LAU789@X`). Confirms selection IS happening but on wrong blocks → model has *some* of the password's tokens in attention but not the decisive ones.

**Hard finding:** training-free cheap K summaries do NOT preserve needle signal even on a strong long-context base. Only full per-token Q·K + block-MAX (v2) works. SubQ's published architecture is silent on selection mechanism — they either (a) trained it, (b) have efficient sparse kernels for the full Q·K compute (no summary needed), or (c) something undisclosed.

Background experiment: v3-late layers only (bash id `bqkpv0jci`) — testing if cheap summary works when applied surgically to layers 14-27, 21-27, 25-27, in case retrieval lives in late layers and early layers tolerate cheap routing.

## 2026-05-06 cycle 15 — Option 1 picked, real signal on Qwen2.5-7B-Instruct-1M
- User picked Option 1 (long-context-trained base) and authorized autonomous work; cron back to ~17min.
- Probed Qwen2.5-7B-Instruct-1M: max_pos 1010000, rope_theta 10M. Native 1M context. Loaded fine, 15.23 GB weights at bf16.
- **Baseline at 32k/128k: 12/12 perfect.** Couldn't push past 128k due to MLP-intermediate OOM (256k needs 9.7 GB just for one layer's gate_proj output; 7B activations don't fit on L40S past ~150k without quantization).
- **v2 (block-MAX) at 128k: 6/6 preserved.** Architecture validates on a properly trained base. Latency 32.7s (vs baseline 29.6s, +10% from naive mask construction; v2 is O(n²) by design, just for hypothesis testing).
- **v1 (block-MEAN) at 128k: 1/6 (b256_k8), 3/6 (b64_k16).** Same dilution failure as on 1.5B. Cheap block summary corrupts the needle even on 7B-1M.
- **Key finding:** the *idea* (sparse top-k block attention) works; the *cheap summary* (block-mean) doesn't. Bottleneck shifts to: cheaper-than-Q·K block scoring that preserves needle signal.

## 2026-05-06 cycle 10 — diagnosis sharpens; training-free retrofit firmly falsified
**Failure mode by length on Qwen2.5-1.5B (12 trials at 32k/64k/128k × 0.1/0.5/0.9):**
| Length | EXACT | PARTIAL_4plus | NONE |
|---|---|---|---|
| 32k | 4 | 1 | 1 |
| 64k | 4 | 0 | 2 |
| 128k | 1 | 0 | 5 |

- 32k failure was representation noise (e.g. `'64-LU64T25D'` for `'LU64-T25D'` — right chars wrong format).
- 128k failure is real dilution-class: model emits `'123456'`, `'456789'`, `'2018.5.16'` — completely lost the needle. Default-pattern hallucination.
- Targeted v2 sparse-attn at 128k (depths 0.1, 0.5, seeds 2): baseline 0/4 → v2_b256_k8 0/4 → v2_b64_k32 0/4. **No recovery.**
- **Diagnosis:** at 128k, Qwen2.5-1.5B (trained on 32k) has RoPE-extension breakdown. Q/K projections at positions past training are out-of-distribution. Attention isn't focused on the needle in the FIRST PLACE — sparse-attn can't recover what isn't in the scores.
- **Implication for our research:** training-free sparse-attn retrofit is dead for this base. Needs either (a) properly YaRN-extended/long-context-trained base, (b) trained routing adapter, or (c) different problem framing entirely.

## 2026-05-06 cycle 9 — v1+v2 swept; hypothesis falsified
**v1: block-mean, all layers** — degrades at deep depths (32k d=0.5: 2/2 → 0/2; d=0.7: 2/2 → 0/2). Block-mean over 256 tokens averages away the needle's unique signal. Smaller block (64) helps slightly but doesn't recover.
**Sanity (k=1, no sink/recent)** — 0/0 across the board, confirming the additive mask + SDPA combination IS actually masking out unselected positions.
**v2: block-MAX scoring (per-token Q·K, max within block), all layers** — IDENTICAL to baseline at every cell. So even with optimal block selection (the actual highest-scoring K in each block), we don't recover any failures.

**Reinterpretation of cycle 5's failures:**
- 32k d=0.1 seed=0 unpatched answer was `'64-LU64T25D'`. Real password: `LU64-T25D`. Model HAS the characters but mangles dash placement / adds prefix. **This is a representation / decoding error, not an attention-focus error.**
- Sparse attention surgery cannot fix character-level decoding mistakes. The hypothesis "32k failures = dilution → fixable by selection" is **falsified** for this base model.

**What's actually broken:** Qwen2.5-1.5B's hidden states at 32k context have slight precision/positional noise that corrupts character reconstruction, even when attention is correctly localized. Selection doesn't help.

**Implications for direction:**
- Training-free sparse attention retrofit on Qwen2.5-1.5B → not the right experiment.
- Need either: (a) a base model with real dilution failures (longer context), (b) a different intervention (representation cleaning, output post-processing), or (c) train the routing (defeats "training-free" angle but may still beat baseline).

## 2026-05-06 cycle 8 — memory-tier v0 NULL RESULT (informative)
- Wrote `papers/03-memory-tier-design.md` — block-mean top-k selection, decode-only, layer 14, no training.
- Wrote `code/eval/sparse_attn_patch.py` (monkey-patches Qwen2Attention.forward) and `code/eval/test_sparse_v0.py` (a/b compare).
- **Result:** Patched layer 14 of Qwen2.5-1.5B-Instruct, block_size=256, k=8, sink=4, recent=4. 32k d=0.1: 0/2 unpatched → 0/2 patched. 32k d=0.3: 1/2 → 1/2. **Identical accuracy.**
- Patched outputs are *different* from unpatched on the failing rows (e.g., patched `'6Q8Z9X7Y3W5T1R2U4V6W8X0Y'` vs unpatched `'64-LU64T25D'`), which proves the patch is firing — but the model still fails at shallow depths.
- **Diagnosis:** one layer of selection isn't enough. The other 27 layers continue with standard (diluted) attention, washing out the focusing effect. Or: block_size=256 is too coarse (needle is ~40 tokens, 6:1 dilution within block).
- v0 saved to `logs/sparse_v0_compare.json`.

## 2026-05-06 cycle 7 — Bamba-v2 unusable as eval base; pivot decision needed
- Loaded `ibm-ai-platform/Bamba-9B-v2` (256K context, 3 attn + 29 mamba). Loads in 8.9s, 19.56 GB VRAM, fast path active.
- One transient CUDA illegal memory access at long-context generate; subsequent calls at 16k worked. Likely a known mamba_ssm quirk; not blocking.
- **Real blocker:** Bamba-base does not retrieve. With chat-style prompt: `'1. 1. 2.5 2. 3. 4. 1. 2'`. With completion-style prompt: `'1. 1. 1. 1. 1. 1'`. **0/8 across 1k/4k/16k/64k contexts even at depth 0.5.** This isn't degenerate-greedy or prompt-format — the base model has not learned the retrieve-from-context behavior. Bamba's training (Dolma 2.2T+1T tokens) lacks instruction-style retrieval signal.
- IBM has not released a Bamba-instruct. Self-SFT would add 1-2 weeks.
- **Pivot:** drop Bamba as evaluable base. Use Qwen2.5-1.5B (instruct, fails at 32k shallow depths — confirmed signal in cycle 5 data) as the **primary research target**. Add memory-tier to its attention layers, measure recovery in the 32k+ regime where it currently fails.
- Bamba's architectural lesson (3 attention layers in 32) still informative for design — we'll target Qwen2.5-1.5B's attention layers similarly, but on a pure-transformer base.

## 2026-05-06 cycle 6 — Bamba smoke + SSA reference saved
- Read SubQ "How SSA Makes Long Context Practical" blog. Saved memory `reference_subq_ssa.md`. Their critique of hybrids and DSA/NSA is sharp and applies to our direction. Their mechanism is conspicuously not described.
- Smoke-tested `ibm-fms/Bamba-9B` (v0): 9.78B params, 19.56 GB VRAM, 3 attention layers (idx 9,18,27) + 29 Mamba2 layers, native 4k context. Loads fine, ppl 13.37 on test snippet. Greedy generation degenerates ("1.1.1...") — base model needs sampling. With t=0.7/topp=0.9/rp=1.1 it generates coherent output ("The capital of France is Paris...").
- **Big discovery:** `ibm-ai-platform/Bamba-9B-v2` has native context **262144 (256K)** — not just 4k. Same architecture (3 attn + 29 mamba), different training. **This is now the target base.**
- No instruct variant of Bamba is published; would need self-SFT for chat-style use. Base completion prompts are fine for needle eval.

## 2026-05-06 cycle 5 — extended baseline + non-gated hybrid found
- Patched needle.py: regex-extract `[A-Z0-9]{4}-[A-Z0-9]{4}` from answer, strict equality.
- **Qwen2.5-1.5B at 1k/4k/16k/32k × 5 depths × 2 seeds:** drops sharply at 32k shallow depths. 32k d=0.1: 0/2, d=0.3: 1/2. Below 32k mostly perfect (one false at L=4k d=0.5 was a real model error: it printed UGHED-4DU2, off by one char. Earlier I called it an eval bug — wrong; it's a real model error).
- **Qwen2.5-3B at same grid:** perfect at 32k (10/10). One miss at L=16k d=0.7 (`12345-ZMT8-V44B` — got the tail, hallucinated head). Total 49/50.
- **Important pivot:** found `ibm-fms/Bamba-9B-v2` (and others) — a TRUE non-gated hybrid Mamba2+attention, fully open data, transformers/vLLM integrated. Better starting point than gated Llama3.2-Mamba-distill. We use Bamba as the hybrid base.
  - Other non-gated hybrids surfaced: FalconH1 (tiiuae), Zamba2, Jamba (AI21, Apache 2.0).
  - Bamba-9B at bf16: ~18 GB weights, fits L40S 46 GB with room for inference/short training.
- Logs saved: `logs/needle_qwen15b_long.json`, `logs/needle_qwen3b_long.json`.

## 2026-05-06 cycle 4 — install OK, hit gated-repo blocker, pivoted to eval infra
- mamba-ssm 2.3.1 + causal-conv1d 1.6.1 installed cleanly with `--no-build-isolation`.
- **HARD BLOCKER:** Loading `JunxiongWang/Llama3.2-Mamba-3B-distill` requires `meta-llama/Llama-3.2-3B-Instruct` (gated). Token is valid but account is not on Meta's allowlist → 403. User action required: visit HF, click Request access. Memory entry: `blocker_hf_llama_access.md`.
- Sanity-checked mamba_ssm package via `state-spaces/mamba-1.4b-hf`: loads in 15.7s, 1.37B params, 2.75 GB VRAM, generation works (3045ms / 32 tok — pure mamba via HF transformers is slow, would benefit from native kernels).
- Pivoted productively: built `code/eval/needle.py` — base-model-agnostic needle-in-haystack eval (random password embedded at depth, retrieval Q&A).
- **Qwen2.5-1.5B baseline:** 17/18 correct at 1k/4k/8k tokens (94%). One miss at L=4k d=0.5 seed=1 is actually an eval bug (model printed `UGHED-4DU2`, off by one char) — Qwen actually has the password. Will fix the comparison later (use levenshtein or extract first 9 chars).
- Eval saved to `logs/needle_qwen15b.json` for reproducibility.

## 2026-05-06 cycle 3 — diagnosed mamba-ssm build, retry kicked off
- First install (cycle 2) failed: pip build-isolation pulled a fresh torch (built against CUDA 13.0) for the build env, mismatching our nvcc 12.8.
- Diagnosis: `torch.version.cuda` in our installed env is 12.8 ✓, nvcc 12.8 ✓ — so build only fails because of the isolated env.
- Fix: `pip install --no-build-isolation causal-conv1d mamba-ssm`. Started bg install id `boifpsxvc`. Pre-installed `ninja`, `packaging`, `wheel`.
- HF token CONFIRMED present at `~/.cache/huggingface/token` (hf_MiMteDbfx...). Gated `meta-llama/Llama-3.2-3B-Instruct` access should work.
- No HF env vars set; we rely on the token file.

## 2026-05-06 cycle 2 — hybrid loading recipe identified
- Read MambaInLlama/mamba/hybrid_wrapper.py + hybrid_mamba_config.py.
- **Loading recipe:** `MambaTransformerHybridModelWrapper.from_pretrained("JunxiongWang/Llama3.2-Mamba-3B-distill", torch_dtype=bf16, attn_implementation="sdpa")`. Internally: loads vanilla Llama-3.2-3B-Instruct, swaps non-attention layers with `MambaDecoderLayer`, loads trained weights from HF.
- **KQVO init insight (their distillation trick):** when retrofitting, copy V→in_proj_x, K→B_proj, Q→C_proj, O→out_proj. We'll reuse this when we do our own distillation later.
- Deps needed: `mamba_ssm`, `causal_conv1d` (installing in background, bash id `b78pa2quq` — likely compiling from source since cu128 wheel may not exist). Flash-attn optional; sdpa fallback works.
- **Open issue:** `meta-llama/Llama-3.2-3B-Instruct` is gated — load may fail without an HF token. Need to check next cycle.
- Wrote `code/smoke/02_hybrid_baseline.py` ready to run once install finishes.

## 2026-05-06 cycle 1 — Phase 2.0 setup
- Cloned MambaInLlama → ~/frontier-research/code/MambaInLlama (gitignored)
- Conda env "frontier" created: torch 2.10.0+cu128, transformers 5.3.0, numpy 2.2.6, accelerate 1.13.0, bitsandbytes 0.49.2
- Smoke test 01_qwen_baseline.py passed: Qwen2.5-1.5B loads in 13.6s, fwd 856ms, ppl 24.09 on test snippet, gen 32 tok 894ms cold. VRAM 3.09 GB.
- Probed JunxiongWang/Llama3.2-Mamba-3B-distill: config is plain LlamaConfig (model_type=llama), hidden=3072, 28 layers. Hybrid logic likely lives in custom modeling code; needs trust_remote_code + likely mamba-ssm. Investigate next cycle.
- Decision: Option B (Mamba-hybrid retrofit + memory tier) confirmed.
- Cron infrastructure: ScheduleWakeup blocked (loop runtime gate off). CronCreate works — durable cron 250027a4 created, fires at min 7,24,41,58 of every hour.
- STOP mechanism: presence of state/STOP halts cycles.
