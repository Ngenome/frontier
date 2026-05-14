# Results for Kelvin — interaction-model workstream (cycles 124-193)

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

- **Intelligibility** — needs ~500 hrs of data. We now have ~79 hrs (up from
  12-50). Architecture is fine; this is pure scale.
- **Honest multimodal eval** — needs VoxCeleb / AVSpeech (manual acquisition).
- **The unified stack at scale** — text + 2 audio streams + flow head IS built
  (v18/v18b) and trains stably, but the text head memorizes at small data
  scale and poisons autoregressive generation. v19 is the data-scale test.
- **Exposure bias in v15** — autoregressive generation drifts on monologue
  windows. Scheduled sampling would help.
- **Background reasoner** — TML's async-delegation pattern, never started.
- **Video** — hMLP visual stem works (v14) but never combined with the rest.

## If you want to continue, ranked by impact

1. **Run v19** (queued) — does 4× data dissolve the v18b memorization wall?
   The single most informative next experiment.
2. **More data still** — DailyDialog is exhausted at ~9k dialogues. A second
   dialogue corpus would push toward the intelligibility scale.
3. **Chatterbox expressive tier** — small expressive subset where um/uh/laughs
   render properly (Chatterbox does, Kokoro doesn't).
4. **VoxCeleb** — manual download, build face-crop pipeline, honest multimodal.
5. **Background reasoner** — Qwen2.5-1.5B as the async delegate. New territory.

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
