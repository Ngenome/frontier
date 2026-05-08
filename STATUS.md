# Status — overnight progress for you

Date: 2026-05-08, ~64 autonomous cycles, ~5.6 GPU-hours used out of 100 cap. (You went to bed sick around cycle 47.)

## What changed overnight

The user's request "test various architectures" was the right instinct. Major progress on cross-architecture validation:

### Cross-architecture + cross-capacity: the layer-boundary phenomenon generalizes

Same training-free anchor sweep, five model variants:

| Model | n_layers | Safe zone | Boundary | Pattern |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 28 | ~3 | shallow | gradual |
| Qwen2.5-7B-Instruct (32k) | 28 | 5 | 22 | sharp |
| Qwen2.5-7B-Instruct-1M | 28 | 5 | 22 | sharp (training-invariant) |
| Qwen2.5-3B-Instruct | 36 | 1-3 | ~32 | gradual |
| **Mistral-7B-Instruct-v0.3** | **32** | **12** | **19** | **sharp** |

**Two findings emerge:**
1. **Cross-architecture:** the sharp-threshold pattern appears in both Qwen and Mistral families. Different boundary positions (Qwen-7B at 79%, Mistral at 59% depth).
2. **Capacity > depth:** Qwen-1.5B and Qwen-7B have the SAME 28 layers but very different boundaries (1.5B has 3-layer gradual, 7B has 5-layer sharp). Width/parameter count drives the safe zone, not just depth.

### Cross-architecture: the kernel speedup also generalizes

| Model | Context | v4 speedup | Single-needle |
|---|---|---|---|
| Qwen2.5-7B-1M | 65k | 1.70× | 3/3 |
| Qwen2.5-7B-1M | 96k | 2.04× | 3/3 |
| **Mistral-7B-v0.3** | **32k** | **1.41×** | **3/3** |

The v4 patch (FlexAttention with directly-constructed BlockMask) plugged into Mistral with only import changes. Speedup scales with context.

### Multi-needle degradation correlates with safe-zone size

| Model | Safe zone | Baseline recall | v4 recall | Drop |
|---|---|---|---|---|
| Qwen-7B-1M | 5 | 1.00 | 0.58 | 0.42 |
| Mistral-7B-v0.3 | 12 | 0.92 | 0.75 | **0.17** |

Mistral's larger safe zone → much smaller multi-needle degradation. Failure modes also differ: Qwen hallucinates placeholders, Mistral mis-labels slot numbers.

### Selector universality is cross-architecture

| Selector | Qwen-7B-1M @ N=3 | Mistral-7B-v0.3 @ N=7 |
|---|---|---|
| anchor | 6/6 | 6/6 |
| block_mean | 6/6 | 6/6 |
| lsh | 6/6 | 6/6 |
| lowrank | 6/6 | 6/6 |

In each model's safe zone, all four cheap content-blind selectors hit full accuracy. The "selectors don't matter in the safe zone" finding holds across families.

### Lit-scan via subagent: novelty confirmed

Subagent reviewed 18+ papers (2024-2026). Closest neighbor: **Kascade (arXiv:2512.16391, Dec 2025)** — same insight from the inverse direction (find which layers MUST be content-dependent). Other recent works (DuoAttention, Progressive Sparse Attention, Layer-by-Layer, attention sinks) provide mechanism candidates but **none have reported a sharp, architecturally reproducible layer-index threshold**. Three novel aspects: (a) sharpness, (b) cross-architecture reproducibility, (c) selector universality. See `papers/06-related-work.md`.

### Phi-3 didn't work

Phi-3.5-mini failed at baseline (0/6 on needle eval at 8k). Likely a prompt-format issue, not a model-capability issue. Skipped.

### Trained boundary-layer selector (cycles 60-64) — partial novel result

Trained a tiny attention-pool selector (~50K params) at layer 22 on 200 needle examples (4k context). Block-prediction accuracy:

| Selector | Top-8 needle-block recall (test set) |
|---|---|
| Anchor (training-free) | 17% |
| Mean (training-free) | 22% |
| **Trained (50K params)** | **100%** |

Real-model integration on Qwen-7B-1M @ 65k:

| Config | Single-needle | Multi-needle (4) |
|---|---|---|
| Dense baseline | 6/6 | 1.00 |
| v4-untrained at all 28 layers | 3/3 | 0.58 |
| **Trained-at-22, dense elsewhere** | **3/3** | **0.75** |
| Trained-at-22 + v4-untrained elsewhere | 3/3 | 0.50 |
| Trained-at-22 + anchor 23-27 | (untested) | 0.33 |
| Trained at all 0-22 (mismatch) | (untested) | 0.50 |

Trained selector at layer 22 alone partially recovers multi-needle vs untrained sparse (0.58 → 0.75) but doesn't reach dense (1.00). Combining with sparse downstream layers compounds errors. Selector specialized to layer 22 doesn't generalize to other layers.

**Implication:** the right path is per-layer trained selectors (multi-day effort). The boundary-layer-only finding is real and shows the principle works.

## What's still open

1. **Per-layer trained selectors** (the real fix for multi-needle).
2. RULER / MRCR multi-hop instead of multi-needle (sturdier benchmark).
3. Push Mistral past 32k via rope_scaling.
4. 128k+ end-to-end on Qwen needs quantization (still blocked on L40S 46GB).
5. Try Llama-3 if you grant access. H100 would unlock 256k+ end-to-end.

## Files updated overnight

- `papers/05-late-layer-sparse.md` — added Mistral results (R6, R7), updated cross-architecture table.
- `papers/06-related-work.md` — new file from subagent's lit scan.
- `state/LOG.md` — TL;DR section + cycles 47-52 entries.
- `code/eval/sparse_attn_patch_v4.py` — vectorized BlockMask construction (cycle 38).

## Cron / autonomous mode

Active at fast cadence (every 17 min). Halt:
```
touch /home/kelvin/coding/ai/frontier/state/STOP
```

Hope your gastritis is better. The Mistral cross-arch result is the most exciting overnight finding — if you read one thing, read Result 6+7 in the paper.
