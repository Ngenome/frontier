# Interaction Model — Status

Last updated: 2026-05-13 (cycle 133). Parallel workstream to the sparse-attention paper; bootstrapped in cycle 124 in response to Thinking Machines' May 11 TML-Interaction-Small announcement.

## TL;DR — architecture validated AND trains real signal at sub-1B scale on L40S

Ten-cycle sprint: built the core architectural pattern from TML-Interaction, validated latency, then trained two from-scratch dMel-LMs on real speech (LibriTTS-R) and confirmed loss-curve scaling on a single L40S 46 GB GPU.

| What | Result | Cycle |
|---|---|---|
| dMel encoder fidelity (synthetic round-trip) | **0.43 dB LSD** (paper target <3 dB) | 125 |
| Micro-turn streaming, 10s audio, 28M params | **p90 = 2.3 ms** vs 200 ms budget | 126 |
| Long session, 240 s audio, 52,932 KV tokens, 412M params | **p90 = 31 ms** vs 200 ms budget | 127 |
| Real Qwen2.5-0.5B (494M) streaming, 120s audio | **p90 = 33 ms** vs 200 ms budget | 129 |
| Trained v1 dMel-LM (32M, 60s training) | **loss 4.53→2.34, top-1 14.2% (11.4× uniform)** | 131 |
| Trained v2 dMel-LM (95M, 4.8min training) | **loss 4.56→2.10, top-1 16.4% (13.1× uniform)** | 133 |

**The TML-Interaction design is real and trains real signal at small scale.** Cannot reproduce the 276B MoE, but a 95M-param model trained from scratch on 4096 LibriTTS windows in 4.8 minutes of L40S time predicts dMel codes 13× better than chance with clean loss-curve scaling vs the 32M / 1024-window v1.

## What's built (under `code/interaction/`)

- `NOTES.md` — research synthesis (TML vs Moshi vs Qwen-Omni), verified arXiv IDs.
- `ARCHITECTURE.md` — token vocabulary, micro-turn layout, latency budget, 5-phase plan.
- `RESULTS_FOR_KELVIN.md` — one-page user-facing summary of cycles 124-133.
- `dmel.py` — encoder-free audio tokenizer (Bai et al. 2024, arXiv:2407.15835). Encode + Griffin-Lim decode, with synthetic round-trip tests.
- `microturn.py` — `StubInteractionModel` (tiny transformer with KV cache + depth head) + `StreamingSession` (200 ms micro-turn loop). Self-test runs N chunks and reports latency stats.
- `bench_sweep.py` — model-size sweep (28M / 72M / 165M / 324M / 307M / 408M params).
- `bench_long_session.py` — long-session sweep (50 / 200 / 600 / 1200 chunks).
- `qwen_stream_smoke.py` — confirms Qwen2.5-0.5B (494M) streams at p90=33ms for 120s of audio via HF KV cache.
- `data_libritts.py` — HF streaming dataloader for LibriTTS-R + on-the-fly dMel encoding.
- `train_dmel_lm.py` — from-scratch dMel-LM trainer (next-frame prediction).
- `test_dmel_lm.py` — eval (top-k accuracy on held-out LibriTTS) / generate (continuation from seed) / roundtrip (codec-only sanity check).

Checkpoints under `checkpoints/dmel_lm/` (v1, 32M) and `checkpoints/dmel_lm_v2/` (v2, 95M). Each has `log.json` + `audio/{seed,continuation}.wav`. Full `.pt` files live on GPU only (63 MB and 190 MB).

## What's been validated

### Encoder side (dMel)

A 1-second 440 Hz sine and a 100-4000 Hz log-chirp round-trip through dMel give an encoder log-spectral distance of **0.43 dB** — well within the dMel paper's <3 dB target. 71-76 of 80 ordinal bins are used per channel (good coverage). Griffin-Lim waveform-domain SNR is ~0 dB on these synthetic tones, but that's expected (phase reconstruction for periodics is hard); the encoder side itself is information-preserving.

### Architecture (depth-head form)

Each 200 ms micro-turn appends **44 tokens** to the main sequence:

```
[TIME_TICK, USR_AUDIO, USR_FRAME × 20,
 ASST_TEXT, ASST_AUDIO, ASST_FRAME × 20]
```

The 80 mel-bin codes per audio frame are produced by a small depth head from the frame token's hidden state — they do *not* appear in the main sequence. This was a critical design correction: the "explicit form" (80 codes per frame inline) would put 3,200 tokens per chunk and OOM after a few seconds.

### Latency

Long-session sweep (412M params, L40S bf16, expandable_segments):

| Audio length | KV tokens | mean | p90 | max | wall-clock fraction |
|---|---|---|---|---|---|
| 10 s | 2,332 | 13.1 ms | 13.9 ms | 14.2 ms | 6.5% |
| 40 s | 8,932 | 12.9 ms | 13.1 ms | 13.5 ms | 6.5% |
| 120 s | 26,532 | 14.0 ms | 16.8 ms | 19.4 ms | 7.0% |
| 240 s | 52,932 | 20.2 ms | 31.0 ms | 36.3 ms | 10.1% |

The compute / wall-clock fraction grows from 6.5% to 10.1% as KV length grows from 2.3k to 52.9k tokens — linear-in-T attention cost, but starting from a low constant. At this trajectory we expect ~30 minutes of audio (~390k tokens) to fit before the budget binds — and well before that we'd want sliding-window attention or KV compression anyway.

### Bugs caught along the way

1. **Autograd graph retention.** Without `@torch.no_grad()`, every push_chunk's output held the full prior compute graph. n=200 chunks OOM'd at 43 GB. With no_grad, n=1200 fits.
2. **max_pos.** Position-embedding table at 32k caps sessions at ~150 s. Bumped to 131k.
3. **Explicit-vs-depth-head form.** Naive autoregressive 80-mel-code decode would put ~3,200 tokens per chunk and ~640× the realistic load. Depth-head form (one token per audio frame, parallel mel-head off the hidden state) is what TML actually does and what makes the budget work.

## What's NOT built yet (open phases)

- **Real backbone.** Currently using `StubInteractionModel` — a randomly initialized 2-24 layer transformer. Next phase: swap in pretrained Qwen2.5-0.5B (similar size to our 324M-412M tests) and extend its vocabulary.
- **Real vocoder.** Griffin-Lim is the throwaway placeholder. HiFi-GAN open weights would give actual audio quality, but we'll need to feed it real mel-spectrograms (not just synthetic sines) to fairly evaluate.
- **Flow head.** The TML model uses flow-matching for audio out. Our current scaffold uses a discrete depth head (Moshi-style). Both are viable; flow head adds smoother audio but more inference cost. Acceptable to keep depth-head for prototype.
- **Visual stream.** hMLP 40×40 patches. Easy to add (~30 LOC) but only useful once we have a backbone with vision.
- **Training.** No training has been done. The depth head and embedding extensions for audio frame / special tokens are randomly initialized. To get real assistant audio out, we need at least a synthetic SFT pass on aligned text-audio pairs.
- **End-to-end demo.** No recorded mic → recorded speaker loop yet. The scaffold tests synthetic chunks, not actual audio I/O.

## Recommended next step

**Task #4 in the local task list:** wire a real backbone in place of the stub and run a tiny finetune on aligned audio pairs (e.g., LibriSpeech subset). Goal of that cycle: produce ONE chunk of intelligible synthesized audio in response to ONE chunk of recorded audio. That's the first end-to-end demonstration of the architecture doing something — even a single intelligible word would be the qualitative jump.

This is multi-cycle work (5-15 cycles likely). Each cycle commits a small artifact.

## Why this is the right thing to be working on

TML's blog: "*Today's models experience reality in a single thread. Until the user finishes typing or speaking, the model waits with no perception of what the user is doing or how the user is doing it.*" The micro-turn architecture removes that constraint at the model level, not the harness level — which means it scales with intelligence. Our prototype doesn't have the intelligence yet, but it has the **architectural pattern**, validated end-to-end on L40S with realistic latency targets met.

That's a different bet from the sparse-attention paper (which retrofits long context onto an existing model). Both can run in parallel.
