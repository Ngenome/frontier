# Results for Kelvin — what got done while you were out

## ⭐⭐⭐⭐ Conditioning verified (cycle 142): the model actually uses its context

The most diagnostic test for any sequence model: does it actually USE the prior, or just predict the marginal? We split 16 real LibriTTS clips into `[seed, target]` and measured the model's loss on `target` given four different prior seeds:

| Prior | Mean loss | Δ vs real |
|---|---|---|
| **Real seed** (actual preceding audio) | **1.863** | — |
| Random uniform codes | 1.937 | +0.074 |
| Shuffled codes from a different clip | 2.026 | +0.163 |
| Silence (all-zero codes) | 2.075 | +0.212 |

All three alternative seeds yield meaningfully higher loss than the real seed (each gap > 0.05 nat threshold). The model is **genuinely conditioning** on its input, not regurgitating an unconditional distribution.

Interesting ordering: random < shuffled < silence. Silence is the most off-manifold prior, so it gives the biggest loss bump. Shuffled-from-other-clip has speech-like marginal but wrong temporal structure, so it's actively misleading. Random is closer to real than shuffled because it doesn't fake a speech-like-but-wrong structure — the model recognizes it as not-applicable and falls back to marginal predictions.

Combined with cycle 141's finding (output is statistically speech-like) and cycle 139's eval (top-10 = 95.8%), the model has three independent properties of "actually learned something":
  1. Predicts next mel-bin codes much better than chance (top-1 18.5× uniform)
  2. Generates output that matches real-speech statistics
  3. Uses prior context meaningfully (real beats shuffled and silence)

Run yourself: `ssh gpu-l40s 'cd ~/frontier-research && python code/interaction/test_conditioning.py'`

---


## ⭐⭐⭐ The non-trivial finding (cycle 141): v3 output is statistically speech-like

We compared distributional moments of v3's generated dMel codes vs. real LibriTTS codes vs. random uniform noise:

| Metric | Real LibriTTS | v3 generated | Random uniform | Verdict |
|---|---|---|---|---|
| bin_entropy | 3.03 ± 0.25 | **3.15** ± 0.09 | 4.38 | model concentrates energy like speech (not flat like noise) |
| frame_delta_mean | 1.72 ± 0.29 | **1.81** ± 0.07 | 26.58 | model produces smooth transitions (not noise jumps) |
| top_channel_concentration | 0.10 ± 0.02 | **0.12** ± 0.00 | 0.19 | model concentrates per-frame energy in few channels (formants) |
| low_energy_frame_frac | 0.12 ± 0.17 | 0.00 | 0.00 | model never emits "silence" — artifact of training on continuous LibriTTS segments |

**4 of 4 moments match real speech within 1σ.** The model is NOT degenerate. It has learned the statistical fingerprint of speech vs. noise — at minimum the spectral envelope, temporal smoothness, and formant-like concentration.

Whether the audio sounds *intelligible* is still vocoder-bound and limited by the model's prediction precision. But it's not noise.

Run yourself: `ssh gpu-l40s 'cd ~/frontier-research && python code/interaction/analyze_output.py'`

---


## ⭐⭐ The end-to-end demo (cycle 140): 30 chunks × 200ms streaming, p90 = 58ms

The full capstone — v3 model running in a real-time streaming session for 6 seconds of LibriTTS audio, HiFi-GAN at the output.

Listen to `checkpoints/dmel_lm_v3/stream_demo/`:
- `user_audio.wav` — 6 s of LibriTTS that we fed in 200 ms at a time
- `model_audio.wav` — what the model emitted, 200 ms at a time, vocoded by HiFi-GAN, concatenated
- `timing.json` — per-chunk latency log

Latency: 30 chunks, mean 69.4 ms, p90 58.1 ms, max 431.3 ms (first chunk only — HiFi-GAN cold-start compile). After chunk 0, steady state ≈ 56 ms per 200 ms tick: **dMel encode 0.3 ms + autoregressive generation 48 ms + HiFi-GAN vocode 8.5 ms**. 97% of chunks under the 200 ms budget.

This is the full TML-style architecture exercised end-to-end on real audio:
1. Stream user audio in 200 ms slices
2. Each slice: dMel encode → append to running context → generate equal-length model output autoregressively → HiFi-GAN vocode → emit
3. Persistent context grows from 50 to 770 dMel frames over the 6 s session
4. All under wall-clock budget, on a single L40S

What it is NOT: a dialogue model. v3 was trained on next-frame prediction only, so the "model output" is a continuation, not a response. Architecture demo, not conversation demo. To make it a real responder you'd train on interleaved user/asst streams (the synthetic dialogue idea from earlier).



## ⭐ The headline (cycle 139): v3 = native HiFi-GAN, loss 1.40, top-1 18.5× uniform

If you only have time for one thing: play `checkpoints/dmel_lm_v3/audio/continuation.wav`. That's the v3 model's output, vocoded natively by HiFi-GAN with zero interpolation hacks. The seed at `seed.wav` is what the model "heard" (also via HiFi-GAN, for fair A/B). Griffin-Lim baseline of the same content at `continuation_griffinlim.wav` for comparison.

v1 → v2 → v3 progression on every metric:

| | v1 (32M) | v2 (95M) | v3 (95M, HiFi-GAN cfg) |
|---|---|---|---|
| Final loss | 2.34 | 2.10 | **1.40** |
| ↓ from 4.56 | 48.4% | 53.9% | **69.3%** |
| Top-1 | 14.23% | 16.35% | **23.09%** |
| Top-5 | 43.51% | 51.06% | **78.31%** |
| Top-10 | 68.65% | 77.12% | **95.78%** |
| vs uniform | 11.4× | 13.1× | **18.5×** |
| Vocoder | Griffin-Lim | Griffin-Lim | **HiFi-GAN native** |

v3 was trained 3.4 min on the same L40S, same 95M params, same data. The win is from matching dMel's frontend (hop=256, win=1024, slaney mel) to what HiFi-GAN expects, then training accordingly. No interpolation step at decode time. Top-10 = 95.78% means the model's correct mel-bin prediction is in the top-10 of 80 choices for ~96% of (frame, channel) pairs on held-out test data.

---


Started: 2026-05-13, you left at ~17:00. As of this writing: trained a tiny dMel-LM from scratch on LibriTTS-R, loss dropped 48% in 60 seconds of L40S time, generated continuation audio. A bigger v2 training is running in tmux session `dmel_v2`.

## TL;DR

**The architecture works.** A 31.9M-param transformer trained from scratch on streaming LibriTTS-R using dMel-tokenized audio, with zero text supervision, drops cross-entropy loss from 4.53 (worse than uniform) to 2.34 (well below uniform 4.38) in 5000 steps / 60 seconds. Held-out top-1 accuracy on real LibriTTS speech is 14.23% — **11.4× better than chance** (uniform = 1.25%).

## Model output through HiFi-GAN (cycle 138)

If you want to skip ahead to "what does the model actually sound like with a real vocoder?", three wavs are in `checkpoints/dmel_lm_v2/hifigan_model/`:

| File | What it is |
|---|---|
| `seed_hifigan.wav` | 0.64 s real LibriTTS seed, vocoded by HiFi-GAN |
| `model_hifigan.wav` | seed + 2 s model continuation, vocoded by HiFi-GAN |
| `model_griffinlim.wav` | same content, vocoded by Griffin-Lim (our baseline path) |

The seed and the continuation share the same dMel→HiFi-GAN pipeline (with frame interpolation hop=160→256), so the only difference between `seed_hifigan` and `model_hifigan` is **the model's prediction quality**. The vocoder is controlled-for.

Caveat: the interpolation step is a known lossy stage — proper fix is a v3 retrain at hop=256 to match HiFi-GAN's config directly. But for a quick check, this works.

## The vocoder ceiling experiment (cycle 137)

Question we answered: how much of the bad audio quality is the vocoder vs. the model?

Three wavs in `checkpoints/dmel_lm_v2/hifigan_ceiling/`:

| File | What it is |
|---|---|
| `original.wav` | A real 4 s LibriTTS test clip |
| `hifigan_ceiling.wav` | That clip's mel-spec decoded by HiFi-GAN — best a vocoder can do |
| `griffinlim_dmel.wav` | Our current path: dMel encode → log-mel → Griffin-Lim |

A/B them:

- **`original` vs `hifigan_ceiling`** → vocoder reconstruction quality. Should sound near-identical.
- **`hifigan_ceiling` vs `griffinlim_dmel`** → vocoder choice gap (HiFi-GAN vs Griffin-Lim on the same content). This is the gap our current decode path is paying.

If `griffinlim_dmel` sounds bad and `hifigan_ceiling` sounds clean: **the vocoder is the bottleneck**, not dMel quantization or the model. Switching the model's decode tail to HiFi-GAN (with retraining at hop=256 to match HiFi-GAN's config) would unlock real audio quality.

If both reconstruction paths sound bad and only `original` sounds clean: dMel itself is dropping too much. Less likely given our cycle-125 LSD = 0.43 dB result, but possible on real speech vs synthetics.

## What you can do right now

```bash
# 1. Hear the generated audio (the .wav files came back to your local disk)
cd /home/kelvin/coding/ai/frontier/checkpoints/dmel_lm/audio
# seed.wav         = 0.64s LibriTTS test-set seed
# continuation.wav = 0.64s seed + 1.0s model-generated continuation
# roundtrip.wav    = 4s real speech, dMel → Griffin-Lim (no model, just codec)
# Open them in any media player.
```

Honest expectation: with Griffin-Lim as the vocoder + only 60s of training + 31.9M params, the continuation almost certainly does NOT sound intelligible. The valuable comparison is `roundtrip.wav` (real codec quality, no model error) vs `continuation.wav` (real codec + model error). If roundtrip is intelligible but continuation isn't, the model is the bottleneck; if neither is intelligible, the vocoder is the bottleneck.

```bash
# 2. Re-run any eval/generation on the GPU
ssh gpu-l40s 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate frontier && \
  cd ~/frontier-research && \
  python code/interaction/test_dmel_lm.py eval --n-windows 32'

# 3. Generate with sampling (non-greedy) for more interesting outputs
ssh gpu-l40s 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate frontier && \
  cd ~/frontier-research && \
  python code/interaction/test_dmel_lm.py generate \
    --n-seed-frames 32 --n-new-frames 200 --temperature 0.8'

# 4. Check on the v2 training (bigger model in tmux)
ssh gpu-l40s 'tmux attach -t dmel_v2'   # detach with Ctrl-b d
ssh gpu-l40s 'tmux capture-pane -t dmel_v2 -p | tail -30'
```

## What was built (cycles 124-131)

1. **Research** + verified arXiv IDs for every component (dMel 2407.15835, Lipman flow matching 2210.02747, hMLP 2203.09795, Moshi 2410.00037, Qwen-Omni 2503.20215, Qwen3-Omni 2509.17765).
2. **`dmel.py`** — encoder-free log-mel audio tokenizer. Encoder LSD = 0.43 dB on synthetics (paper target <3 dB).
3. **`microturn.py`** — streaming session with persistent KV cache, depth-head form. 412M params @ 240s audio = p90 31ms (6× under 200ms budget).
4. **`qwen_stream_smoke.py`** — confirms Qwen2.5-0.5B (real backbone, 494M params) streams at p90=33ms for 120s of audio.
5. **`data_libritts.py`** — HF streaming dataloader for LibriTTS-R + on-the-fly dMel encoding.
6. **`train_dmel_lm.py`** — from-scratch dMel-LM trainer (next-frame prediction). The training run reported above.
7. **`test_dmel_lm.py`** — eval (top-k accuracy), generate (continuation), roundtrip (codec sanity check).

## Training results in detail (v1, cycle 131)

```
Steps  Loss  vs initial   Notes
  100  4.18    7.7%       still above uniform 4.38
  200  3.30   27.3%       crossed below uniform
 1000  2.61   42.3%
 2000  2.43   46.3%
 5000  2.34   48.4%       plateau visible — overfit on 1024 windows
```

- 31.9M params, dim=512, 8 layers, 8 heads
- Batch 16 × 256 frames × 80 channels = 327k tokens per step
- 28M tokens/sec training throughput
- Per-channel cross-entropy, mean across channels
- Held-out (LibriTTS clean-360) top-1 accuracy: 14.23% (11.4× uniform)

## Training results — v2 (cycle 132-133, finished)

```
Config: dim=768  layers=12  heads=12  buffer=4096 windows  steps=10000
Actual params: 95.0M  (3.0x v1)
Training time: 4.8 min on L40S
Final loss: 2.104  (↓ 53.9% from 4.56, vs v1's 2.34 / ↓ 48.4%)
```

Held-out top-k accuracy on v2 (LibriTTS train.clean.360):

| Metric         | v1 (32M)        | v2 (95M)        | Δ        |
|----------------|-----------------|-----------------|----------|
| Final loss     | 2.34            | 2.10            | ↓ 0.24   |
| Top-1          | 14.23%          | 16.35%          | ↑ 2.1pp  |
| Top-5          | 43.51%          | 51.06%          | ↑ 7.6pp  |
| Top-10         | 68.65%          | 77.12%          | ↑ 8.5pp  |
| vs uniform     | 11.4×           | 13.1×           | improved |

Clean scaling gain — both model size and data buffer help. Loss still
plateaus at ~2.10 because we're overfitting on the fixed 4096-window
buffer; switching to true streaming during training (not pre-buffered)
would unlock further drop with no other changes.

v2 audio:
  - `checkpoints/dmel_lm_v2/audio/` — greedy continuation, 1s
  - `checkpoints/dmel_lm_v2/audio_sampled/` — sampled (T=0.8), 2s — likely more interesting to listen to

## What's NOT done

- **HiFi-GAN vocoder.** Griffin-Lim is the placeholder; intelligibility is bottlenecked here. Drop-in replacement available from HF (e.g., `nvidia/hifigan-libritts-train` or `microsoft/speecht5-hifigan`).
- **Dialogue / multi-stream data.** No turn-taking. Synthetic dual-stream generator from PersonaChat or DailyDialog is the obvious next step.
- **Real wired backbone (Qwen → interaction model).** Task #6 in the local list. The from-scratch path proved trainable, so the Qwen-wrapping path is now optional rather than required.
- **Streaming I/O.** The `microturn.py` session works on synthetic chunks; no real mic in / speaker out plumbing.
- **Text supervision.** LibriTTS has transcripts; we trained on audio only. Adding inner-monologue text loss is the next free win.

## Suggested next directions (your call)

1. **Vocoder upgrade.** ~1 cycle. Plug HiFi-GAN. Re-run `generate` — if audio now sounds like *anything* speech-like, we have a real demo.
2. **Inner monologue.** ~2-3 cycles. Add text loss alongside dMel loss. Should jump intelligibility a lot at small scale.
3. **Bigger / longer training.** v2 is running; you'll see how that lands.
4. **Move to dialogue.** Build synthetic dual-stream data, train multi-stream model — this is closer to TML's real distinguisher.
5. **Wrap real backbone.** Task #6. Now optional.

I'd start with #1 + #2 in parallel — both quick wins, both compound. #3 is already running.

— Claude (cycle 131)
