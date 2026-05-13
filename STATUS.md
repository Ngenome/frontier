# Status — when you wake up

Date: 2026-05-09 (overnight cycles 75–110, plus lit-scan cycles 118–121), ~121 autonomous cycles, ~8 GPU-hours used out of 100 cap.

## TL;DR — the major novel results

**(1) Trained selectors (28 × ~11K params = ~320K total, trained on 80 examples) preserve multi-needle quality at 0.5% sparsity, with prefill 2.12× faster than dense and end-to-end 1.6–1.8× faster:**

| Config @ Qwen-7B-1M (5 seeds × 4 needles) | char_avg | strict | E2E speedup |
|---|---|---|---|
| Dense baseline @ 65k | 0.958 | 0.917 | 1.00× |
| **Trained selectors @ 65k, k_blocks=4** | **1.000** | **1.000** | **1.58×** |
| Dense baseline @ 96k | 0.806 | 0.650 | 1.00× |
| **Trained selectors @ 96k, k_blocks=4** | **0.975** | 0.900 | **1.80×** |
| Dense baseline @ 128k (3 seeds, separate procs) | 0.958 | 0.917 | 1.00× |
| **Trained selectors @ 128k, k_blocks=4** | **1.000** | **1.000** | (not measured) |

**(2) Sparse beats dense at long context.** At 96k and 128k, dense Qwen-7B-1M falls into placeholder hallucination ("password #1: 1234-XXXX, ...") on some seeds; trained selectors never do.

**(3) Mechanism: tier-dependent functional decomposition.** Per-layer recall@4 + skip-layer ablation + permutation tests reveal three tiers (Results 18, 20, 21, 22):
- **9 strong retrievers** (recall ≥ 0.85, esp. layer-22 boundary at 1.00): find needles. Transferable — permuting them costs only 0.07 char_avg.
- **13 moderate retrievers** (recall 0.55–0.85): provide layer-bound aligned-regularization. Permuting them collapses char_avg by 0.42 (worse than dense baseline).
- **6 weak retrievers** (recall < 0.55): non-load-bearing — droppable with no quality cost.

Functional decomposition of 320K trained params: ~100K transferable + ~140K layer-bound + ~70K dead weight. Substituting trained selection with cheap content-blind selection (v4 at all 28 layers) gives char_avg 0.675 — *worse* than dense baseline 0.944. **Training is essential at long context** to prevent both the cycle-18 "cheap fails at strong retrievers" failure AND the dense "thin-spread placeholder hallucination" failure.

**(4) Generalization limit:** safe extrapolation up to ~5× training context length before deep-needle recall collapses. Selectors trained at 16k generalize cleanly to 65-96k; cliff at depth 0.77 in 96k (4.7× extrapolation).

## How to use this

```python
import torch, sys
sys.path.insert(0, 'code/eval')
from sparse_attn_patch_v5 import load_selectors, patch_all_v5, restore

# Load 28 trained selectors (~320K params total, file is 1.35 MB)
selectors = load_selectors('data/selector/all_layer_selectors_16k.pt',
                           device='cuda', dtype=torch.bfloat16,
                           nonlinearity='gelu')

# Patch model — block_size=128, k_blocks=4 (the operating point), sink/recent default 4
originals = patch_all_v5(model, selectors, block_size=128, k_blocks=4)
# ... do generation ...
restore(model, originals)  # back to dense
```

## What changed this week (cycles 75–110, all overnight)

**Recovery & reproduction (75-78):**
- **Recovered from instance OS hang** (cycle 75): `/tmp` scripts wiped, but selector tensors and 37 GB of training data survived. Loader durably reconstructed at `code/eval/sparse_attn_patch_v5.py`.
- **Headline reproduces** at 65k: 1.00 char_avg, 1.58× speedup (cycle 76).
- **96k inversion finding** (cycle 77): patched 0.85 strict / 0.93 char_avg vs dense 0.65 / 0.81. Sparse beats dense at long context — the kind of thing that makes a paper.
- **char_avg eval added** (cycle 78): finer-grained 0..1 score that ignores dash misplacement and partial-credits character runs.

**Frontier & ablations (79-83):**
- **Sparsity frontier** (cycle 79): k_blocks=4 (~0.5% of context) preserves full quality at 96k. Plus sink+recent, ~1.6% of context attended.
- **Clean speedup with warmup** (cycle 80): 1.58× at 65k, 1.80× at 96k. Speedup essentially flat across k_blocks once warmup is honest.
- **Mistral cross-arch** (cycle 82): 1.16× speedup at 32k Mistral with the same recipe. Mistral's 12-layer safe zone vs Qwen's 5 means no inversion in Mistral.
- **bf16 nondeterminism finding REVISED** (cycle 83): turns out it's narrower than the cycle 78 framing. Honest claim: "compiled FlexAttention is more reproducible than dense SDPA *under batched eval*" — the dense kernel selection is state-dependent in batched runs.

**128k + paper + cleanup (84-88):**
- **128k inversion confirmed** (cycle 84): patched 1.000 / dense 0.958 char_avg, 3 seeds in separate processes. Cycle 16's "128k OOMs" was conditional — single-process single-prompt fits. Cycle 71's MLP chunking is the batch-eval workaround.
- **Selector parameter analysis** (cycle 85): the layer-22 boundary is visible in trained-selector norms (token_proj +44% above neighbors). Layer 0's attn_score is single-feature-directional. Late layers are uniform; early layers have high variance. Architectural inhomogeneity is encoded in the trained parameters.
- **Paper update** (cycle 86): added Results 16-19 covering inversion, frontier, weight analysis, batched-eval reproducibility. Updated abstract.
- **block_size ablation** (cycle 87): 128 dominates 256 on both axes (1.000 vs 0.975 char_avg, 1.92× vs 1.75× speedup). 64 isn't viable — FlexAttention floor. Production confirmed.
- **README updated** (cycle 88) to match STATUS.md and paper.

**Analysis & mechanism (89-98):**
- **Prefill/decode breakdown** (cycle 89): the 1.80× e2e speedup is fully prefill-driven (2.12× prefill, 0.74× decode). Decode wrapper has Python overhead.
- **Decode fast-path attempted, NEGATIVE result** (cycle 90): added a fast-path that defers small q_len calls to `original_forward` directly. Didn't change measured numbers.
- **Cycle 89 decode-overhead claim refuted** (cycle 103): direct A/B test of "patch-throughout" vs "patch-only-prefill-then-restore" shows bit-identical timing at max_new ∈ {64, 128}. The cycle 89 "0.74× decode" was a measurement artifact — `torch.compile` dispatch overhead bleeding into the linear-fit slope. The fast-path from cycle 90 IS sufficient; no deployment workaround needed.
- **Selector recall@k instrumentation** (cycle 91): trained selectors put 71% of needle blocks in top-4 at 96k. Layer 22 has recall 1.00 (perfect).
- **Multi-seed recall + 32k-trained comparison** (cycles 92-93): with 3 seeds, **65k recall 0.732 > 96k recall 0.676**. Cliff at depth 0.77 in 96k (42% recall vs 73-80% at shallower depths). Mechanism: 96k depth 0.77 = 4.7× training distance. **Safe extrapolation up to ~5× training context length** before deep-needle recall collapses. 32k-trained selectors don't fix the cliff — bottleneck is data diversity, not training context length.
- **Per-layer recall corrected and aggregated** (cycle 95): cycle 91's "layer 15 picks end-of-context" was a single-seed artifact. Cleaner finding: **layer 1 has recall 0.000 across ALL 6 configs** — picks the same fixed block range regardless of needles. Position-fixed selector, not content-based.
- **Skip-layer ablation: 22 of 28 selectors load-bearing** (cycles 96-97): drop 6 weak-retriever layers (0, 1, 3, 15, 19, 24) → quality preserved at 1.000 char_avg at 96k (slight 0.04 drop at 65k). Quality breaks when crossing into moderate retrievers. Bidirectional architectural inhomogeneity: late layers tolerate any selector AND early layers don't need any specific one.
- **Paper Result 21 added** (cycle 98): mechanism story across Result 18 (parameter statistics), Result 20 (recall@4), Result 21 (skip ablation). Trained selectors do real work in layers 4-22.

**Mechanism deep-dive (cycles 103-110):**
- **Cycle 89 decode-overhead claim refuted** (cycle 103): direct A/B test of "patch throughout" vs "patch only for prefill" → bit-identical timing. The cycle-89 "0.74× decode" was a `torch.compile` overhead artifact in the linear-fit slope. Deployment story simplifies: install patch and run normally.
- **Two-tier inversion mechanism** (cycle 104): patching ONLY strong retrievers gives no inversion benefit (0.938 vs baseline 0.938); patching the OTHER 19 layers gives the full inversion (0.938 vs 0.812). The cycle-77 inversion comes from sparse attention at the *moderate* retrievers, not the strong ones.
- **Inversion is context-specific** (cycle 106): at 65k where dense doesn't fail, the regularization mechanism doesn't fire. The two-tier mechanism only activates when there's a placeholder-hallucination failure to prevent (96k+).
- **v4 (training-free) FAILS worse than dense at 96k** (cycle 107): char_avg 0.675 vs dense 0.944. Refutes "any top-k focus prevents failure" — top-k restriction alone isn't the inversion mechanism. Trained selection is essential.
- **Moderate selectors are layer-specific** (cycle 108): permuting trained selectors among the 13 moderate-retriever layers collapses char_avg from 1.000 to 0.583 (worse than dense). Each moderate selector learned layer-specific patterns.
- **Strong selectors are ~interchangeable** (cycle 109): permuting the 9 strong retriever selectors only drops char_avg by 0.07 (vs 0.42 for moderates). Strong retrievers all do the same job (find needles) and that function transfers across layers; moderates do layer-bound work.
- **Paper Results 22 finalized** (cycles 105, 108, 110): mechanism story converges to a tier-dependent layer-specificity claim. 320K trained params split into ~100K transferable (strong) + ~140K layer-bound (moderate) + ~70K dead weight (weak).

## What changed since (cycles 118–121, lit-scan)

No GPU work. Subagent-delegated lit-scan refresh of 2025–2026 sparse-attention literature, with explicit verification step after subagent hallucinations were caught.

- **Cycle 118:** spawned scan; subagent returned 10 candidate arXiv IDs with topic claims. All flagged UNVERIFIED — agents have been observed to fabricate plausible IDs.
- **Cycle 119:** verified the strongest claim. **arXiv:2506.16640 (ASEntmax, Vasylenko et al., ICLR 2026) is real** and its abstract is direct mechanism convergence with our cycle-77 inversion: *"non-informative tokens accumulate attention probability mass, leading to dispersion and representational collapse."* Their fix: alpha-entmax at training time. Ours: trained-selector retrofit at inference time. Independent attacks, same diagnosis. Specific numbers from the agent (e.g., "96.4% vs 0% on Reverse") were NOT verified — likely confabulated; cited only the abstract framing.
- **Cycle 120:** added a "Comparison with concurrent work — ASEntmax" paragraph to `papers/05-late-layer-sparse.md` Discussion. Stuck to verified facts only (title, authors, abstract verbatim, complementary-fix framing).
- **Cycle 121:** batch-verified remaining 8 cycle-118 IDs at arxiv.org. **7 of 10 IDs verified real with matching topics, 3 are real but were mischaracterized by the agent, 0 fully fabricated.** Updated `papers/06-related-work.md` with cautious entries — citing only what was verified, listing mischaracterized entries separately. Strongest next candidates worth reading-before-citing: Stream (arXiv:2510.19875), BSFA (arXiv:2512.07011).
- **Lesson logged in LOG and 06-related-work:** subagent paper IDs can be real while specific claims are confabulated. Title verification is necessary; claim verification requires reading the PDF.

## Architecture story across the project

1. **Cycles 18–21:** sharp layer-22 boundary in Qwen-7B; cheap selectors work for last 5 layers, full Q·K block-MAX needed elsewhere; 100% layer coverage at decode.
2. **Cycles 36–38:** FlexAttention with directly-constructed `BlockMask` gives 32.7× single-layer speedup at 128k.
3. **Cycles 42–56:** boundary is architectural (same in non-1M Qwen-7B), generalizes to Mistral (12-layer safe zone), depends on capacity not just depth (Qwen-1.5B has only 3-layer safe zone).
4. **Cycles 60–67:** small trained selectors at boundary preserve single-needle but multi-needle needs per-layer training; 28 trained selectors get 0.83 multi-needle + 1.45× speedup.
5. **Cycles 68–72:** 16k-trained selectors → 1.00 multi-needle at 65k/96k; 0.92 at 128k; 0.83 at 192k. MLP chunking unblocks 192k end-to-end.
6. **Cycles 75–80 (this week):** recovery + clean re-verification. Found inversion at 96k, sparsity frontier at k=4, bf16 stability bonus.

Full paper at `papers/05-late-layer-sparse.md` (note: the paper draft predates cycles 75–80 and should be updated).

## Open

1. **RULER / MRCR** — sturdier benchmark than my 4-needle eval. Would test whether the 96k/128k inversion (sparse > dense) replicates on a real benchmark — the most important sturdiness check.
2. **Deep-depth-weighted training run** — 200 multi-needle examples with 50% at depths 0.7-0.95 to test whether the depth-0.77 cliff at 96k closes. Cycle 93 showed 32k-context training doesn't fix it; need data diversity. (Previously OOM'd at 300 examples; need careful disk + memory hygiene.)
3. **256k end-to-end** — bottleneck is the 14.6 GB KV cache, not attention or MLP. Needs offloading or KV quantization.
4. **Mechanism of the long-context inversion** — Layer 15 has recall 0.00 and picks only end-of-context blocks (cycle 91). Candidate for the placeholder-hallucination signal trail. Patching only layer 15 in dense baseline might isolate.
5. ~~**Decode wrapper fix**~~ — RESOLVED in cycle 103: there's no decode wrapper overhead to fix. Just install the patch and run normally.

## Cron

Active at fast cadence. Halt:
```
touch /home/kelvin/coding/ai/frontier/state/STOP
```

Get well.
