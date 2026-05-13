# Interaction Model — Research Notes

Started 2026-05-13 (cycle 124). Goal: validate the feasibility of building a small interaction model in the style of Thinking Machines' TML-Interaction-Small (2026-05-11 announcement). Single L40S 46GB. Cannot train a 276B MoE; CAN build a 50-300M proof-of-concept that exercises the same architectural pattern.

## TML-Interaction's distinctive design choices

The 2026-05-11 blog post claims four design choices that distinguish TML from prior real-time speech models:

1. **Time-aligned micro-turns.** 200ms input/output chunks interleaved into a single token stream. The model sees `[in_0, out_0, in_1, out_1, ...]` rather than `[user_turn_complete, model_turn_complete, ...]`. Silence and overlap are part of the context.
2. **Encoder-free early fusion.** Audio in via **dMel** (discretized log-mel spectrogram), not Whisper-style encoder or RVQ codec. Audio out via **flow head**, not RVQ codebook. Vision in via **hMLP** of 40×40 patches, no separate vision encoder. All co-trained from scratch.
3. **Streaming sessions.** Client sends 200ms chunks as separate requests; the inference server appends to a persistent in-GPU KV sequence. Upstreamed to SGLang.
4. **Background-model delegation.** Real-time interaction model + async heavy reasoner sharing context. For deeper work the lightweight interactive model dispatches and merges results.

These differ meaningfully from the closest existing systems:

| Component | Moshi (Kyutai, 2024) | Qwen2.5-Omni (2025) | Qwen3-Omni (Sep 2025) | TML-Interaction (2026) |
|---|---|---|---|---|
| Frame rate | 80 ms (12.5 Hz, Mimi codec) | 2 s blocks | Absolute time IDs | 200 ms micro-turns |
| Audio in | Mimi codec (RVQ) | Whisper-style encoder | Whisper + time IDs | **dMel (no encoder)** |
| Audio out | Mimi RVQ depth + temporal TF | Sliding-window DiT | Talker MoE | **Flow head** |
| Vision in | (none) | Image encoder | Image encoder | **hMLP, 40×40 patches** |
| Backbone | Helium-7B | Thinker-Talker | Thinker-Talker MoE | Single MoE 276B / 12B active |
| Background reasoner | No | No | No | Yes |

**Key insight for our scale:** the encoder-free design is *easier* to build small than competitors' RVQ codecs. We don't need to train a Mimi-style audio codec from scratch.

## Component sourcing

What we can reuse vs. what we must build:

| Component | Spec | Source | Status |
|---|---|---|---|
| dMel audio tokenizer | log-mel + ordinal binning | arXiv:2407.15835 (Apple, Bai et al. 2024) | Build from scratch (~50 LOC) |
| Mel vocoder for audio out | Mel → waveform | HiFi-GAN open weights, or Griffin-Lim for prototype | Off-the-shelf |
| Flow matching head | Lipman 2022, arXiv:2210.02747 | facebookresearch/flow_matching (Meta) | Use library |
| hMLP visual stem | Touvron 2022, arXiv:2203.09795 | Reimplementable from paper (~30 LOC) | Build from scratch |
| Backbone transformer | Qwen2.5-0.5B or 1.5B, or train tiny | HF transformers | Use Qwen as backbone |
| Streaming KV / micro-turn loop | Persistent KV across 200ms chunks | Custom; SGLang has the prod version | Build from scratch (this is the core artifact) |
| Mimi codec (alternative) | 12.5 Hz, RVQ | kyutai/moshi (Apache 2.0) | Available if dMel doesn't pan out |

## Latency budget (200ms per micro-turn)

| Stage | Budget | Notes |
|---|---|---|
| Audio capture & dMel encode | <5 ms | 200 ms of 16 kHz audio → 50 frames × 80 mel bins. Trivial. |
| Forward pass (input embed → logits) | ~150 ms | Largest component; depends on model size & seq len |
| Audio out (flow head sample) | ~30 ms | Few-step flow matching |
| Waveform decode | <5 ms | Mel → wave via HiFi-GAN |
| Network + framing | ~10 ms | Same-machine: negligible |
| **Total** | **~200 ms** | Tight on L40S for >2B params |

At 1.5B params on L40S with bf16 + FlashAttention + warmed KV cache, prefill of 50 new tokens against an existing context should be ~30-60 ms. Decode of ~10 tokens (text + audio codes) ~30-50 ms. **Latency budget is realistic at 0.5-1.5B params.**

## Why this is tractable at small scale

The blog says: "While we expect the interactivity to improve with model scale, our larger pretrained models are currently too slow to serve in this setting." — i.e. **even TML chose smaller-than-frontier for serving**, because real-time constrains the model. The bottleneck for our project is *quality*, not architecture. The architecture works at small scale; the small model just won't be smart.

Our goal is therefore architecture validation: prove the 200ms micro-turn loop runs, the streaming session keeps KV across chunks, dMel round-trips audio acceptably, and a tiny model can emit text+audio concurrent with input.

## Reading queue (verified arXiv IDs)

Read-before-cite, per the cycle-118-121 lesson:

- arXiv:2410.00037 — Moshi paper. Need the full PDF for depth-transformer/temporal-transformer details.
- arXiv:2407.15835 — dMel (Apple). Primary source for audio tokenization.
- arXiv:2210.02747 — Lipman flow matching (orig). For audio decoder.
- arXiv:2203.09795 — Three things about ViTs (Touvron). For hMLP stem.
- arXiv:2503.20215 — Qwen2.5-Omni technical report. For Thinker-Talker comparison.
- arXiv:2509.17765 — Qwen3-Omni technical report. Closest 2025 streaming baseline.
- arXiv:2412.06264 — Flow Matching Guide + Code (Meta). Companion to the library.

## Open questions

1. **Is dMel quality acceptable end-to-end?** The Apple paper trains dMel-based RichTTS and gets reasonable WER. Need to verify on our prototype before committing.
2. **Flow head vs. RVQ codebook for audio out?** Flow is continuous, fewer params, but autoregressive in time. RVQ is discrete, well-trodden but needs a codebook. Start with simplest (Griffin-Lim or HiFi-GAN frozen vocoder for prototype) and add flow later.
3. **How to train without 1016 H100s?** Cannot do TML's training. Options: (a) finetune existing TTS+ASR-instructed model, (b) train tiny from scratch on small dataset for architecture validation only.

## Pivot vs. continue

The current project (sparse-attention retrofit on Qwen-7B-1M) is a complete research workstream with a draft paper. This interaction-model effort runs as a **parallel workstream** under `code/interaction/`, not a replacement. The two share infrastructure: the GPU, the conda env, possibly the small-model backbone.
