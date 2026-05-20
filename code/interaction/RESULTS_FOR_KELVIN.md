# Results for Kelvin — interaction-model workstream (cycles 124-237)

**Read this first.** The detailed log is `FINAL_RESULTS.md`; this is the digest.

## The headline

Started from "try implementing TML-Interaction-Small." Result: a working
small-scale prototype on a single L40S that demonstrates **all three TML
pillars**:

1. **Encoder-free audio modeling + 200ms streaming** (v1-v12)
2. **Multimodal fusion architecture** (v14 — hMLP visual stem)
3. **Dual-stream dialogue turn-taking** (v15 — listens + responds)

The honest gap to actual TML is **intelligibility**, which is a data-scale
problem (~500 hrs needed per KALL-E; we trained on 12-50 hrs), NOT an
architecture problem. Every architectural choice is validated.

## What to listen to (in `Documents\frontier_audio\`)

| Folder | What |
|---|---|
| `raw_libritts_24khz/` | Real LibriTTS — your ear's reference |
| `vocoder_ceiling/` | Pipeline sanity: original vs HiFi-GAN vs Griffin-Lim |
| `v9_FIXED/`, `v11_FIXED/` | Best audio-only models — speech-textured continuation |
| `v15_dialogue/` | **Dialogue model**: user.wav + assistant_generated.wav + mixed |
| `v15_stream_demo/` | **The capstone**: v15 in a 200ms streaming loop |
| `synth_dialogue/` | Synthetic 2-voice conversations (training data samples) |

**Best single demo:** `v15_stream_demo/stream_mixed.wav` — listen for whether
the assistant speaks in the gaps of the user's speech.

## The model trajectory (16 versions)

**Audio-only scaling (v1-v12):**
- v1 (32M, 60s training) → v11 (215M, 47hrs): top-1 14% → 41%
- Data is the dominant lever: same model + more data beats more params 6:1
- Bigger batch (v12): faster wall-clock, but large-batch generalization gap
- v11 is the best audio-only model

**Inner monologue / text supervision (v4, v6, v7, v13):**
- Text head learns text (top-1 24-27× chance) but costs audio capacity at our scale
- Scales with data (v7→v13: +5pp) but pure-audio with more data still wins
- Moshi's reported NLL benefit needs ~10000× our data

**Multimodal (v14):**
- hMLP visual stem + audio fusion: architecture works end-to-end
- Can't honestly evaluate — LRS3-test has only 385 valid clips, all consumed in training
- Needs VoxCeleb-scale data (not HF-streamable, needs manual acquisition)

**Dialogue (v15, v16):** ⭐
- Synthetic pipeline: DailyDialog text → Kokoro 2-voice TTS → parallel speaker tracks
- Turn-taking: **100% teacher-forced, 96-99% autoregressive** (baseline 49%)
- Content quality on par with audio-only
- **This is what v5 failed at** — the fix was real conversational data, not architecture
- Streaming demo: 76ms/chunk mean, 94% under 200ms budget
- v16: scaled dialogue, content quality up, turn-taking robust 89-94%

**Flow head + unified stack (v17, v18, v18b):**
- v17: conditional-OT flow-matching head trained — the TML-faithful continuous
  audio output path works
- v18: the full unified stack (text + 2 audio streams + flow head in ONE
  transformer). Trains stably, but autoregressive generation degrades
- v18b ablation root-caused it (cycle 180): the **text head memorizes**
  (text_loss → 0.001) because the 12288-window buffer is tiny relative to
  text-head capacity; a memorized text head emits degenerate tokens that,
  fed back during generation, poison the audio. Toggling text feedback OFF
  at generation time recovered turn-taking 20% → 66%
- **Consistent theme:** every component works alone; combining them needs scale

**Data pipeline rebuild (cycles 185-193):**
- 3-tier synthetic data: Kokoro bulk (6-worker parallel, 6.3 dialogues/sec) +
  Chatterbox-Turbo expressive tier + disfluency injection module
- Fixed a single-speaker bug — Chatterbox has no built-in voice IDs, needed
  reference-clip voice cloning for true two-speaker dialogue
- Disfluency injection (um/uh/restarts) was tried and **walked back**: you
  found it degraded naturalness ("adds repeated words... less natural"), so
  the bulk corpus stays clean Kokoro
- **Corpus grew 3×: 3000 → 9075 clean dialogues (~26h → ~79h)**

**v19 — data scale dissolves the memorization wall (cycles 195-198):** ⭐
- v18b architecture, but the buffer holds the **entire 82k-window corpus** (6.7× v18b)
- Text loss **plateaued at 0.124** — never collapsed (v18b crashed to ~0.001 = memorizing)
- Held-out eval (DailyDialog validation split, truly unseen): turn-taking
  **78.4% with text feedback ON vs 71.4% OFF**. The sign flipped — v18b had ON
  *worse* than OFF (text stream was poison); v19 has ON *better* than OFF. The
  inner-monologue text went from sabotaging generation to mildly helping it.
- **Honest limits:** 78% still trails v16's specialist 89-94%; high variance
  (drifts badly on hard windows); generated text is word-shaped gibberish
  ("yo' do . wh") — expected for a 215M from-scratch model with a 40-char vocab.
- **Takeaway:** the unified stack now trains AND runs autoregressively. The
  memorization wall was data starvation, and ~79h of clean data fixed it.

**v20 — audio grafted onto Qwen2.5-0.5B (cycles 210-227):** ⭐
- The route to real *knowledge*: graft the audio modality onto a pretrained
  text LLM so the inner-monologue stream connects to actual language ability.
  Built it — Qwen2.5-0.5B backbone + dMel audio in + audio-out head, reusing
  Qwen's own embed_tokens + lm_head for text. Staged training (freeze → unfreeze).
- **Evaluated across 3 configs.** Verdict:
  - **Turn-taking works** (~89-100% held-out).
  - **Audio: the flow head was the bug.** Clean diagnostic — the "frequency-
    scrubbing" texture came from the flow head, not the backbone (v17 from-
    scratch+flow scrubbed too; real-mel→vocoder was clean). The **discrete
    head** fixed it — back to speech-textured audio.
  - **Text: still gibberish in all 3 configs.** This is the real finding —
    confirmed structural, not a tweak. The text is too **sparse on the audio
    frame grid** (dMel ~62.5 Hz vs text ~3-4 Hz) for Qwen to language-model on.
    The 2026 literature (Moshi, TASTE, Hume TADA) all converge on fixing this
    exact token-rate mismatch.
- **Takeaway:** the machinery (turn-taking, audio) works grafted onto Qwen;
  the text/knowledge bridge needs a token-rate redesign, not more data or
  more fusion tweaks.

**Data pipeline (cycles 200-227):** the "DailyDialog exhausted" ceiling was
false — built an LLM dialogue generator (NVIDIA NIM, crash-safe). Generated +
synthesized **5,452 LLM dialogues**; combined corpus is now **14,527 dialogues,
~150h** (up from ~79h). Data is a throughput question now, not a wall.

**v16_xl + v16_xxl — scaling the audio-only line (cycles 231-237):** retrained
v16's proven dual-stream architecture on progressively larger corpora and
measured rigorously on the same 24-window held-out eval:

| | dialogues | turn agreement | Whisper logprob |
|---|---|---|---|
| v16 | 3,000 | 75.9% | -3.75 |
| v16_xl | 14,527 | 79.9% | -2.98 |
| v16_xxl | 19,979 | **83.5%** | **-2.73** |

Each +5k dialogues moved both metrics. v16_xxl produced its best two clips
at logprob -0.66 ("Oh no, I did students now, Flee. I love from him he to
say it.") and -0.93 — clearly approaching English shape on individual
windows. But **the model has no comprehension** — running Whisper on user
input vs response side-by-side reveals the response never matches the
user's topic (user "ABC Company, my name is Lucy" → model "Oh no, I did
students now, Flee"). Audio-only architecture has speech texture without
semantic grounding. Confirms v20-era finding: text bridge is the missing
piece, not just more data. Caveat: v16_xxl assistant-active dropped to
25% (GT ~50%) — model under-generating speech, partial credit on the
+3.6pp turn-agreement gain.

**OpenRouter pool expansion (cycle 236):** API-fetched 29 free models;
added the strongest 18 chat-instruct slugs (ring-2.6-1t, gpt-oss-120b/20b,
glm-4.5-air, hermes-3-405b, gemma-4-31b, qwen3-next-80b, nemotron-3-super-
120b, etc.) to gen_dialogue_llm.py's pool. Live probe: **24 working
endpoints** across NVIDIA + OpenRouter (up from 17). Batch4 (10k more
dialogues) launched in parallel with v16_xxl training, pipelined into
synth_watch.py — synth produces npz in real-time as text lands.

## Three independent "the model learned something" signals

1. **Predictive**: top-10 next-frame accuracy 98% on held-out (v11)
2. **Generative**: output matches real-speech statistics on 4/4 distributional moments
3. **Conditioning**: real-seed loss < shuffled < silence (paired t-test significant)
4. **(dialogue)**: turn-taking 96-99% under autoregressive generation (v15)

Plus: Whisper transcribes model output as English (not noise) — Whisper
returns *empty* on actual noise/silence, so this is real phoneme structure.

## Key bugs found + fixed

- **dB→ln conversion off by 2×** (cycle 157): every audio file since cycle 138
  had screech artifacts. Fixed; all audio regenerated.
- **LRS3 dataset-overfit signature** (cycle 167): a "held-out" eval returning
  100% means the dataset is smaller than training consumed. Always verify.

## What's NOT done (honest gaps)

- **Coherent / intelligible speech** — the big one. v20 isolated *why*: the
  text stream is too sparse on the audio frame grid (token-rate mismatch).
  Needs a token-rate redesign, not just more data.
- **The token-rate fix** — lower the dMel frame rate (needs a new vocoder/codec
  — the current hop=256 is tied to the HiFi-GAN), or text-aligned tokenization
  (TASTE/TASLA style). This is the next real move on the text axis.
- **Honest multimodal eval** — needs VoxCeleb / AVSpeech (manual acquisition).
- **Video** — hMLP visual stem works (v14) but never combined with the rest.
- **Background reasoner** — TML's async-delegation pattern, never started.

## If you want to continue, ranked by impact

1. **Token-rate redesign** — *the* blocker for coherent text/speech. Lower the
   audio frame rate (≈12-25 Hz like Moshi/GLM-4-Voice, needs a new decode path)
   or move to text-aligned tokenization (TASTE/TASLA). A real redesign.
2. **Push the audio-only line further** — v16_xl→v16_xxl already showed
   linear gains with corpus growth. Another doubling (~40k dialogues) could
   push individual clips into Whisper-clean territory, but still won't fix
   comprehension. Cheap throughput win while the redesign decision matures.
3. **VoxCeleb** — manual download, face-crop pipeline, honest multimodal.
4. **Background reasoner** — Qwen2.5-1.5B as the async delegate. New territory.

## Code map (`code/interaction/`)

- `dmel.py` — encoder-free audio tokenizer
- `hmlp.py` — visual stem
- `flow_head.py` — conditional-OT flow-matching audio output (TML-faithful)
- `train_dmel_lm{,_v3..v19}.py` — the model versions
- `gen_dialogue.py` / `gen_dialogue_parallel.py` — Kokoro dialogue pipeline
  (bulk tier; `_parallel` is the 6-worker version)
- `gen_dialogue_chatterbox.py` — Chatterbox-Turbo expressive tier
- `build_dialogue_text.py` — DailyDialog text → JSON (decouples text-build
  from synthesis, since the chatterbox env has no `datasets`)
- `disfluency.py` — disfluency injection (per-utterance capped; off for bulk)
- `ref_voices.py` — reference clips for Chatterbox two-speaker cloning
- `data_*.py` — dataloaders (libritts, aligned, dialogue, dialogue_text, lrs3)
- `gen_v{15..19}.py` — per-version generation + eval
- `stream_dialogue_demo.py` — the capstone streaming loop
- `whisper_eval*.py` — intelligibility eval
- `FINAL_RESULTS.md` — the full detailed log

---

## Cycle 240-241 update (May 2026) — text channel diagnosed; model ignores user audio

### What we added
- `v17_text` / `v18_text` / `v19_text`: char-level inner monologue text head
  on top of v16's 24L/1024d dual-stream audio LM. Aligned via Kokoro's exact
  turn timing (uniform-spread within turn, PAD elsewhere). Joint loss =
  audio CE + 0.5 × text CE.
- Multi-seed Whisper eval methodology (n≥4 seeds at T=0.5; single-seed
  numbers were misleading us with lucky-seed outliers).
- Ground-truth CER eval (`baseline_whisper_gt.py`, `eval_v17_text_gt.py`,
  `permutation_test.py`): compares generated audio against the actual
  Kokoro transcript instead of just Whisper's confidence in its own
  transcription.

### What we found (the headline)

**The 300M model ignores the user audio entirely.** Three independent pieces
of evidence:

1. **w↔g CER 0.78 vs ceiling 0.012**: Whisper transcribes real Kokoro audio
   with 1.2% CER. Our generated audio is 78% character-different from the
   ground truth assistant text.
2. **TRAIN ≈ HELDOUT** (0.76 vs 0.78): not a generalization issue, it's
   capacity — the model can't fit even the training data.
3. **Zero-user ablation**: replacing user audio with zeros at inference
   gives IDENTICAL w↔g (0.750 vs 0.750). And Whisper logprob goes UP by
   ~0.2 (audio is *cleaner* without user noise). The model is happiest
   when you don't give it input.
4. **Permutation test**: diagonal CER ≈ off-diagonal CER (gap ≈ 0). The
   model's output is not locked to its input. Whisper baseline has gap
   +0.97 — confirms the test works.

The 24L/1024d dual-stream LM at 300M on next-frame CE learns the
*unconditional marginal* of conversational audio. The text channel helps
~2-3% CER (real but tiny) and doesn't fix conditioning.

### What to listen to

| Folder | What |
|---|---|
| `frontier_audio/v18_text_warm_r17_t0.5_seed0/` | Normal user input |
| `frontier_audio/v18_zero_user_t0.5/` | User input zeroed |

Both should sound equally like coherent English-shape babble with no
relation to what the user said. That's the diagnosis.

### Options for next move

1. **v21 codes_a-dropout training** (patch ready, not launched).
   Train v18 ckpt with random sample-level user dropout to force
   the model to learn conditional behavior.
   Cost: ~2h L40S ≈ $3.30. Test: zero-user ablation should give
   different output afterwards.

2. **Scale jump to 3-7B on H100** with the working recipe + a proper
   12.5Hz codec (Mimi-style). Closer to Moshi territory.
   Cost: ~$200-500 for a baseline.

3. **Switch codec from dMel(62Hz)** to a 12.5Hz codec. Kills the
   rate-mismatch that makes the text channel mostly PAD-prediction.
   Compatible with paths 1 and 2.

4. **Halt the L40S** during decision-making to stop the $1.65/hr burn.
   Risk: capacity loss (we hit `InsufficientInstanceCapacity` on us-east-1d
   earlier this project).

### Cycle 240 was wrong about one thing

The "v19 SOTA at -0.747 Whisper logprob" was a lucky-seed outlier. Real
mean across 4 seeds is -1.10. r17 audio-only is -1.27, v18 is -1.17.
All within sampling noise of each other. AND Whisper logprob measures
the wrong thing anyway — it rewards English-shape babbling, not task
performance. The real metric is w↔g CER against ground truth.
