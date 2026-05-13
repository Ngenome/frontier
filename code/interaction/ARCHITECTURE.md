# Interaction Model — Architecture Design

Draft 2026-05-13 (cycle 124). Target: smallest model that exercises every TML design choice (micro-turn streaming, encoder-free fusion, flow head out, persistent KV). Validates the *pattern*, not the *quality*.

## 1. Token vocabulary

Single shared vocabulary spans text + audio + special:

```
[ 0 … 32000 )        text BPE (Qwen2.5 tokenizer)
[ 32000 … 38400 )    dMel audio codes
                       80 mel bins × 80 ordinal intensity bins = 6400
                       (laid out as 80 mel-bin "channels", each contributing 80 codes)
[ 38400 … 38416 )    16 special tokens:
                       <PAD>, <BOS>, <EOS>, <SILENCE>,
                       <USR_AUDIO>, <USR_VIDEO>, <USR_TEXT>,
                       <ASST_AUDIO>, <ASST_TEXT>, <ASST_FLOW_AUDIO>,
                       <TURN_BOUNDARY>, <TIME_TICK_200MS>,
                       <BG_DELEGATE>, <BG_RESULT>,
                       <PAUSE>, <RESERVED>
```

Visual patches (40×40 from images) feed in as **embedding vectors directly**, not tokens — hMLP projects them into the model's hidden dim, and we use a special position marker to indicate "next embedding slot is a visual patch". This sidesteps having to discretize images.

## 2. Micro-turn layout

A **micro-turn** is exactly 200 ms of wall-clock activity, encoded as a fixed-shape block of tokens. Layout for one micro-turn at time t:

```
<TIME_TICK_200MS>                # 1 token — marks the start of this micro-turn
<USR_AUDIO> [20 audio frames]    # 21 tokens — user's audio
                                 #  20 frames = 200ms ÷ 10ms hop (100 fps)
                                 #  each "frame" carries 80 mel-bin codes predicted
                                 #  in parallel by a depth head, so the position
                                 #  cost in the main transformer is just 20
                                 #  "frame tokens" per direction
<USR_VIDEO> [0 to N patches]     # 1 + N×K tokens — visual patches if frame present
                                 #  at 5fps video → 1 frame per 200ms → 1 image
                                 #  → hMLP into 16-64 patch embeddings
<ASST_TEXT> [0 to M text toks]   # 1 + M tokens — text the model emitted
                                 #  (the "inner monologue" — Moshi-style)
<ASST_FLOW_AUDIO> [20 frames]    # 21 tokens — model's audio output
                                 #  flow-matched, conditioned on hidden states
```

**Key property:** the layout *length* of a micro-turn is bounded. With dMel-parallel encoding (predict 80 mel-bin channels in parallel from each frame token via a small depth head à la Moshi), the position cost in the main backbone is just **20 frame tokens** per direction; the 80 mel-channel codes attached to each frame are emitted by the depth head, not by the main transformer.

Compressed shape per 200ms micro-turn:
- 1 time tick
- 1 + 20 = 21 user-audio tokens
- 1 + V_in visual tokens (typically 0, or ~16-64 when a frame is present)
- 1 + M assistant-text tokens (typically 0-3)
- 1 + 20 = 21 assistant-audio tokens

**Total: ~45-110 tokens per 200ms micro-turn.** At 200ms/turn that's ~225-550 tok/s, well within decode budget for a sub-1B backbone.

## 3. Streaming session

A session is a single growing sequence in GPU memory. The client streams 200ms chunks; for each chunk:

```
client_chunk = (audio_pcm_200ms, optional_image_or_none)
              ↓
server appends to running sequence:
   <TIME_TICK_200MS>
   <USR_AUDIO>  + dMel(audio_pcm_200ms)   [50 frame tokens]
   <USR_VIDEO>  + hMLP_embed(image)       [N patch tokens, if image]
              ↓
forward pass: generate up to budget tokens:
   <ASST_TEXT>  + maybe-text-tokens
   <ASST_FLOW_AUDIO> + 50 audio frame tokens
              ↓
stream back to client:
   text_chunk_so_far, flow→mel→waveform→200ms audio_pcm
```

**Persistent KV:** the appended tokens incrementally extend the KV cache. No reallocation per chunk. The next chunk's prefill is only the new tokens.

**Concurrent in/out:** since every micro-turn always has slots for both `<USR_AUDIO>` and `<ASST_FLOW_AUDIO>`, the model is always "speaking" (possibly silence) and always "listening" (possibly silence). This is the architectural difference from turn-based models.

## 4. Backbone

For prototype: **Qwen2.5-0.5B-Instruct** (24-layer, 896 hidden, 14 heads, GQA). Why:
- Already runs at L40S latency targets.
- Has the text vocabulary we extend; embedding init transfers.
- Open weights (Apache 2.0).
- We add the audio + video heads on top; backbone weights are LoRA-finetuned or fully finetuned at small scale.

Modifications to the backbone:
- **Embedding table:** extend from 32000 to 38416 tokens. New embeddings init from N(0, 0.02). Visual embeddings come from hMLP and are summed into the embedding stream directly (no extra token).
- **Output head:** keep text logits 0..32000. Add a separate **audio depth-head** that emits 80 parallel mel-channel codes per audio frame token (Moshi-style depth transformer, but tiny: 2 layers, 256 dim).
- **Flow head:** small conditional flow-matching MLP that takes the backbone's hidden state at `<ASST_FLOW_AUDIO>` positions and emits a continuous mel vector. We can use this *or* the depth-head, depending on quality.

## 5. Latency budget breakdown (200 ms)

Measured target on L40S, bf16, FlashAttention 2, warmed KV cache, context length ~5000 tokens:

| Stage | Target | Worst case |
|---|---|---|
| Receive audio chunk (PCM 200ms@16kHz) | <1 ms | <1 ms |
| dMel encode (20 frames × 80 mel bins, log + bin) | 1-3 ms | 5 ms |
| hMLP visual stem (only if image present) | 3-10 ms | 20 ms |
| Append to KV + prefill new tokens (~50-100 tok) | 30-60 ms | 100 ms |
| Decode (~50 audio + ~3 text tokens) | 50-100 ms | 150 ms |
| Flow head sample (4-8 steps, 50 mel vecs) | 20-30 ms | 60 ms |
| HiFi-GAN vocoder (mel → 16kHz PCM 200ms) | 5-15 ms | 30 ms |
| Send PCM chunk | <1 ms | <1 ms |
| **Total** | **~150-200 ms** | **~350 ms (over budget)** |

This is tight. The first version may fall to ~250-300ms per chunk on L40S; we'll optimize from there. **Acceptable for prototype** — TML reports ~400ms turn-taking latency for their own model in FD-bench v1.

## 6. Training objective

Multi-task loss summed per token:

```
L_text  = CE on assistant text tokens (standard LM loss)
L_audio = CE on dMel codes (each of 80 mel bins, predicted in parallel by depth-head)
       or 
        = flow-matching loss on continuous mel vectors (if using flow head)
L_silence = small BCE on "should I be silent now?" binary, to teach turn-taking
```

For the smallest prototype: just `L_audio + L_text` is enough; silence learning is implicit if we have enough turn-taking examples.

## 7. Where the L40S limits us

| Constraint | L40S limit | TML's full model |
|---|---|---|
| Model size | ~1.5B bf16 with reasonable batch | 276B MoE / 12B active |
| Training compute | Days of finetune | 1016 H100s × weeks pretrain |
| Training data | <1k hours of speech | undisclosed, vast |
| Real-time inference | viable up to ~3B params | their model deployed on multiple H100s |

**What's still demonstrable on L40S:**
- Architecture correctness end-to-end
- 200 ms micro-turn loop running at real-time
- Concurrent in/out streams
- dMel round-trip quality
- Persistent KV streaming session

**What we can't show:**
- Intelligence comparable to GPT-realtime-2 or TML-small
- Multimodal benchmark wins

## 8. Phased build plan

**Phase 1 — core scaffold (cycles 124-130).** Build the streaming session + micro-turn loop with a stub model that just echoes. Validate timing.

**Phase 2 — dMel + vocoder (cycles 130-135).** Implement dMel encode/decode, plug in HiFi-GAN or Griffin-Lim for vocoder. Verify audio round-trip quality.

**Phase 3 — wire backbone (cycles 135-145).** Plug Qwen2.5-0.5B in as the LM. Test that it can ingest the extended vocabulary and generate dMel codes from a finetuned head.

**Phase 4 — short finetune (cycles 145-160).** Tiny dataset (LibriSpeech subset or VoxPopuli), finetune the heads + LoRA on the backbone. Measure turn-taking on FD-bench-style synthetic eval.

**Phase 5 — visual + concurrent (cycles 160+).** Add hMLP visual stem and the "speak while listening" test.

This is a 30-50 cycle research line, in parallel with the existing sparse-attention paper. Each cycle commits a small testable artifact.
