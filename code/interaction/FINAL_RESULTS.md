# Final Results — Interaction-Model Workstream

Sprint cycles 124-235. Started in response to Thinking Machines' May 11 2026 TML-Interaction announcement. Goal: validate the TML architectural pattern at sub-1B scale on single L40S, train from scratch, surface what works and what doesn't.

## The headline

We have a **from-scratch dMel-LM** trained on real LibriTTS audio that:
- Runs the **TML micro-turn architecture end-to-end** at p90 = 58 ms / 200 ms tick (6× under budget on L40S)
- **Predicts the next mel-bin code correctly 38% of the time** on held-out test audio (30× chance) and is in the top-10 for 98% of frames (near ceiling)
- Generates **statistically speech-textured** output: matches real LibriTTS on 4/4 spectrogram fingerprint moments
- Genuinely **uses its context** (real-seed loss < shuffled < silence, paired t-test significant)

The model output isn't intelligible — it sounds like speech-textured babble rather than words. Per KALL-E's data scaling law, intelligibility needs ~500 hrs of training data; we trained on 23 hrs.

## The version trajectory

| Version | Architecture | Data | Audio top-1 | Top-5 | Top-10 | Notes |
|---|---|---|---|---|---|---|
| v1 | 32M, hop=160 | 1024 win | 14.23% | 43.51% | 68.65% | First working model |
| v2 | 95M, hop=160 | 4096 win | 16.35% | 51.06% | 77.12% | More params helped |
| v3 | 95M, **hop=256** (HiFi-GAN native) | 4096 win | 23.09% | 78.31% | 95.78% | Switched to HiFi-GAN-compat dMel |
| v4 | 95M + text head (uniform spread) | 4096 win | — | — | — | ❌ Text task degenerate |
| v5 | 95M + paired-speaker turn marker | 4096 pairs | — | — | — | ❌ Turn marker ignored (t=0.08) |
| v6 | 95M + text head (Whisper-aligned) | 1024 win | 17.99% | 68.98% | 90.18% | Text supervision works (24× chance); audio overfit |
| v7 | Same as v6, 4× more data | 4096 win | 20.87% | 74.96% | 94.37% | Less overfit but still loses to v3 |
| v8 | 95M (v3 arch) | **16384 win** | 27.81% | 86.18% | 98.03% | Data scaling: +5pp top-1 |
| v9 | 95M, clean.360 | 32768 win | **37.81%** | **88.05%** | 97.62% | Data scaling: +10pp top-1 |
| v10 | **215M**, clean.360 | 32768 win | 39.36% | 89.64% | 97.93% | Capacity lever: only +1.55pp top-1 vs v9 |
| v11 | 215M, clean.360 | **65536 win** | **41.09%** | **90.84%** | **98.06%** | 2× more data, +1.73pp top-1 vs v10 |
| v12 | 215M, same data as v11 | **batch=64** | 41.19% | 90.92% | 98.07% | Bigger batch crushed train loss (1.27 vs 1.35) but held-out flat — large-batch generalization gap |
| v13 | 215M + text head | 16384 aligned win | 26.32% | 84.14% | 96.61% | Inner monologue scales (vs v7: 20.87%) but still loses to audio-only — text head costs audio capacity at our scale |
| v14 | 215M + hMLP visual | LRS3 385 valid clips | implausible | implausible | implausible | Multimodal plumbing works end-to-end; eval untrustworthy — LRS3-test too small (385 valid clips all consumed in training) |
| v15 | 95M dual-stream | 500 synth dialogues | 39.3% (speech) | 91.2% (speech) | — | **Turn-taking works**: 100% teacher-forced, 99% autoregressive on transition windows. Real dialogue data succeeds where v5's fake paired clips failed. |
| v16 | 215M dual-stream | 3000 synth dialogues | **44.9% (speech)** | **95.1% (speech)** | — | Scaled dialogue: content quality up (+5.6pp top-1, beats v11's audio-only 41%), turn-taking 99.9%, autoregressive robustness 89-94% (vs v15's 72-79%) |
| v17 | 215M + flow head | clean.360 16k win | flow_loss 0.12 | — | — | TML-faithful output: continuous mel via flow matching instead of discrete depth head. Generation pipeline works end-to-end. |
| v18 | 209M unified | 12k dialogue win | flow 0.107 / text 0.0001 | — | — | Full TML stack (text+2 audio+flow). Trains stably but autoregressive gen degrades (turn-taking 46%) — text head memorizes + poisons feedback |
| v18b | 215M unified, discrete | 12k dialogue win | audio CE 0.45 / text 0.001 | — | — | Ablation: discrete head instead of flow → 9-20% turn-taking. Toggle test: text feedback OFF recovers to 66%. Confirms text head is the poison. |
| v19 | 215M unified, discrete | **82k dialogue win** (full corpus) | audio CE 0.54 / **text 0.124** | — | — | v18b retrained on 6.7× data. Text loss **plateaued at 0.124, did not collapse** — no memorization. Held-out turn-taking 78.4% with text feedback ON > 71.4% OFF: text stream flipped from poison to net-helpful. Still trails v16's 89-94%; high variance. |

## What worked

1. **Architecture validation** (cycles 124-129)
   - dMel encoder: 0.43 dB LSD (paper target <3 dB) on synthetic round-trip
   - 200 ms micro-turn streaming with persistent KV cache: p90 = 31 ms at 240 s sessions / 412M params
   - Real Qwen2.5-0.5B (494M) confirms same budget at HF cache scale
   - Encoder-free design (dMel + future hMLP) is genuinely simpler than Moshi's Mimi codec

2. **From-scratch training** (cycles 130-133, 137-140)
   - Streaming HF datasets work fine; LibriTTS-R is the working free source
   - HiFi-GAN-compatible dMel config (hop=256, slaney) + SpeechBrain HiFi-GAN vocoder = direct native decode, no interpolation
   - End-to-end streaming demo runs the full architecture on real audio at 57 ms/200 ms tick

3. **Three independent "the model learned something" signals** (cycles 139, 141, 142)
   - Predictive: top-10 = 95.78% (v3) / 98.03% (v8) / 97.62% (v9)
   - Generative fingerprint: matches real speech on 4/4 distributional moments
   - Conditioning: real-seed loss 1.86 < random 1.94 < shuffled 2.03 < silence 2.07 (paired t > 2)

4. **Data scaling dominates capacity scaling** (cycles 149-154, 161)
   - v3 (2.9 hrs) → v8 (11.6 hrs), **same 95M model**, +4× data: top-1 23 → 28 (+5pp)
   - v8 → v9 (23.3 hrs), **same 95M model**, +2× data + 3.6× source diversity: top-1 28 → 38 (+10pp)
   - v9 → v10 (same data), **2.3× bigger model** (95M → 215M): top-1 38 → 39 (+1.55pp)
   - v10 → v11 (same 215M), **+2× data**: top-1 39 → 41 (+1.73pp)
   - **Data has 6× the impact of equivalent compute spent on parameters at this scale.** Top-10 saturated near 98%; further gains come from sharpening exact prediction.

5. **Whisper-coherence vs top-k can diverge** (cycle 158-161)
   - Multi-seed Whisper transcription of model outputs reveals a second quality axis.
   - v9 (smaller, less data) has **better Whisper logprob** (-1.32 mean) than v10 (-2.42) or v11 (-3.49).
   - But v11's transcripts are visibly **longer and more sentence-shaped** — they include real-English structure with occasional non-words ("Xangroa", "Casied") that drag Whisper's per-word confidence.
   - v9 outputs short common phrases ("Thank you. Bye. Bye.") — Whisper-easy but lexically narrow.
   - Two metrics measure different things: top-k = per-frame precision; Whisper-lp = pattern-matchable-to-English-phonemes.
   - Whisper baselines confirm it doesn't hallucinate on noise (white noise/silence/random codes → empty transcription). Real LibriTTS sits at -0.28.

6. **Critical bug fix** (cycle 157)
   - dB → ln(amplitude) conversion was using `/20` instead of `/10`. Every continuation.wav generated since cycle 138 had half-magnitude log-mel values fed to HiFi-GAN → screech artifacts on real audio + extra noise on model output.
   - Fixed; regenerated audio for all checkpoints. Audio is now clean enough that Whisper transcribes it.

7. **Whisper-coherence intelligibility eval** (cycles 158-159)
   - Multi-seed Whisper-small transcription on model outputs reveals second quality axis.
   - Baselines confirm Whisper doesn't hallucinate on noise (empty output on white noise/silence/random codes). Real LibriTTS sits at -0.28 logprob.
   - v9 and v3 produce audio that Whisper hears as English (logprob -0.77 / -0.92). Phoneme structure is real.
   - v10 / v11 produce more elaborate sentence-shaped output but with occasional non-words that drag Whisper logprob.
   - **Two metrics measure different things**: top-k = per-frame precision; Whisper-lp = pattern-matchable English phonemes.

8. **Inner monologue at scale** (cycle 164)
   - v13 (16k aligned windows, 215M+text) gives audio top-1 26.32% vs v7's 20.87% (smaller buffer) — confirms inner monologue scales with data.
   - But v11 (audio-only, 65k windows) is 41.09% top-1 — pure-audio wins because audio data > text-paired data at our budget.
   - Moshi's reported NLL benefit from inner monologue (4.36 → 2.77) is at 7M-hour scale. We have 12-50 hours. The technique works; the magnitude needs orders-of-magnitude more data.

9. **Multimodal architecture wired** (cycle 165)
   - v14 = hMLP (11M params, 96×96 → 4 patches per frame at 48px) + additive per-frame fusion with audio embedding + DMelLM backbone.
   - Architecture validated: forward pass works, gradients flow, training drops loss.
   - Eval untrustworthy on LRS3-test (1300 clips total). Would need VoxCeleb (~2400 hrs) for honest speaker-disjoint train/test eval.

10. **Dataset-overfit signature + LRS3 too small** (cycles 165-167)
    - v14's 100% held-out was traced definitively: LRS3-test has only **385 valid clips** (≥2.56s audio + ≥64 video frames) out of 1321 total. v14 trained on all 385 (~104 epochs). No honest held-out is possible — the whole valid pool was consumed in training.
    - Lesson: when a "held-out" eval returns 100%, suspect the dataset is smaller than the training consumed. Always verify train/test disjointness by replaying the trainer's exact collection logic.
    - Honest AV eval needs VoxCeleb (~150k clips) / AVSpeech / SpeakerVid-5M scale.

11. **Dual-stream turn-taking works with real dialogue data** (cycles 168-170)
    - Built a synthetic dialogue pipeline: DailyDialog text → Kokoro TTS (2 voices) → parallel speaker-A/speaker-B audio tracks (turn-taking by construction).
    - v15 (95M dual-stream model, shared FrameEmbedding + learned per-role vectors, predicts assistant stream) trained on 500 synthetic conversations.
    - Turn-taking accuracy: **100% teacher-forced** (vs 48.7% always-silent baseline), **99% autoregressive** on real turn-transition windows. Content quality (39.3% top-1 on speech frames) on par with audio-only v11.
    - **This is what v5 failed at.** v5 used fake paired LibriTTS clips + a sentinel turn-boundary frame — the model ignored it (paired t = 0.08). The fix was *data*: genuine conversational structure, not architecture.
    - Exposure bias caveat: autoregressive generation drifts on monologue windows (continuous speech) — teacher-forced eval overstates monologue stability.
    - The synthetic-dialogue pipeline (Kokoro is fast: 500 dialogues in 219s) makes dialogue data a non-bottleneck.

12. **Dialogue scaling helps both content and robustness** (cycle 175)
    - v16 (215M, 3000 dialogues — 6× v15's data, 2.3× params): B-speech top-1 39.3% → 44.9% (now beats v11's audio-only 41% — two streams of context > one).
    - Autoregressive turn-taking robustness: v15's 72-79% on 12-59s sequences → v16's 89-94% on 14-27s. Scaling reduced exposure-bias drift.
    - Voice identity holds: the role embeddings keep the assistant in its assigned voice (user-verified by ear).

13. **Flow-head output — TML-faithful** (cycles 174, 176)
    - TML uses dMel discrete tokens for INPUT but a *flow head* (Lipman 2022) for continuous mel OUTPUT. v1-v16 used a Moshi-style discrete depth head — a real divergence.
    - Built `flow_head.py` (conditional OT flow matching, 1.07M params) and v17 = v11's exact backbone with flow head swapped in. One-variable test.
    - Generation pipeline works end-to-end: backbone → flow_head.sample (8 ODE steps) → continuous mel → HiFi-GAN.
    - flow_loss (velocity MSE) plateaus at 0.12 — not comparable to discrete CE; quality is an ear test (discrete v11_FIXED vs continuous v17_flowhead).

14. **Unified stack — composes and trains, but can't run autoregressively at our scale** (cycles 178-180)
    - v18 = the full TML stack in one model: text + user-audio + assistant-audio input, flow-head + text-head output. Trained on synthetic dialogue with EXACT per-frame text alignment (from Kokoro's saved utterance timing — no Whisper needed).
    - Training is stable: both losses drop cleanly, no catastrophic interference *during* training. The architecture composes.
    - But autoregressive *generation* degrades: v18 turn-taking 46% (v16 dialogue-only was 89-94%), generated text degenerate.
    - v18b ablation (discrete head instead of flow head) → 9-20% turn-taking — *worse*, ruling out the flow head as the cause.
    - **Root cause, confirmed by toggle test:** the text head memorizes training text (loss → 0.001), produces degenerate garbage on held-out, and that garbage fed back into the autoregressive context poisons the audio streams. Disabling text feedback recovers turn-taking 20% → 66%.
    - At Moshi's 7M-hr scale the text head wouldn't memorize, so the feedback would help as designed. **The fix is data scale, not architecture.**

15. **Data-pipeline rebuild — 3× the dialogue corpus, clean** (cycles 185-194)
    - The v18/v18b root cause is data scale, so the next move is more dialogue data. Built a 3-tier synthetic pipeline: Kokoro bulk (6-worker parallel, 6.3 dialogues/sec — GPU-compute-bound, plateaus at 6 workers on one L40S), a Chatterbox-Turbo expressive tier, and a disfluency-injection module.
    - **Single-speaker bug:** Chatterbox has no built-in voice IDs — `generate()` used one default voice for every turn, so "two-speaker" dialogue came out single-speaker. Fixed with reference-clip voice cloning (`ref_voices.py` synthesizes two distinct clips with Kokoro's `af_heart`/`am_adam`; Chatterbox clones them per speaker). User-verified by ear.
    - **Disfluency walk-back:** injected um/uh/restarts/hesitations into the text. User listened and found it *degraded* naturalness ("adds repeated words... less natural") — the per-word restart logic stacked into a robotic stutter. Reworked `disfluency.py` to per-utterance caps (≤1 restart/hesitation/emphasis each), but for the bulk corpus the decision was: stay clean. Disfluency remains available for the Chatterbox expressive tier where um/uh render properly.
    - **Process lesson:** the disfluent bulk run (6075 dialogues) and a training launch happened *before* the user heard a sample — wasted compute. Validate samples with the user *before* bulk/training runs, not after.
    - **Corpus grew 3×:** 3000 → **9075 clean dialogues** (~26h → ~79h). DailyDialog is now exhausted at ~9k qualifying conversations.
16. **v19 — data scale dissolves the text-memorization wall** (cycles 195-198)
    - v19 = v18b architecture, but the buffer holds the **entire 82,376-window clean corpus** (6.7× v18b's 12,288), every unique window, no repeated subset. Same step budget, same batch size (16 — v12 showed bigger batches widen the generalization gap, the opposite of what's wanted here).
    - **Training:** text loss **plateaued at 0.124** and never collapsed. v18b's had crashed to ~0.001 (memorization). ~100× higher and flat = the text head is generalizing, not memorizing.
    - **Eval gotcha:** the full-corpus buffer left zero held-out data in the training dir — the eval initially failed with "no held-out window." Fixed properly by synthesizing a true holdout from DailyDialog's `validation` split (never trained on). Same lesson as v14: when an eval can't find held-out data, the training consumed more than you think.
    - **Held-out result (24 turn-balanced windows):** turn-taking **78.4% mean with text feedback ON vs 71.4% OFF**. The sign flipped — v18b had ON *worse* than OFF (text stream net-harmful, "poison"); v19 has ON *better* than OFF. The inner-monologue text stream went from sabotaging generation to mildly helping it. **The memorization wall was a data-scale problem, and data scale fixed it — confirmed.**
    - **Honest limits:** 78% still trails v16 (dialogue-only specialist, 89-94%) — unifying text+audio still costs something. High variance (windows range 3-100%) — exposure-bias drift still wrecks hard windows. Generated inner-monologue text is word-shaped gibberish ("yo' do . wh"), degenerating to vowel-spam on the drift windows — expected for a 215M from-scratch model with a 40-char vocab and no language knowledge; the point is it's now *non-toxic* gibberish.

17. **LLM-generated dialogue data pipeline** (cycles 200-212)
    - "DailyDialog is exhausted" was a false ceiling — LLMs generate dialogue
      text on demand. `gen_dialogue_llm.py`: calls free NVIDIA NIM endpoints
      (12 verified models, OpenAI-compatible), streaming, `.env` keys,
      cached startup probe, `---`-delimited plain-text output (NOT JSON —
      truncation-tolerant). `gen_dialogue_parallel.py` gained a JSON-input
      mode so the LLM text flows straight into the Kokoro synthesis pipeline.
    - Tuning, all empirical: streaming fixed a 240s timeout; few-shot examples
      in the *system* prompt anchor dialogue length; asking for a *believable*
      count (12, not 25) fixes the model's under-delivery; hard request bounds
      (90s socket + 75s deadline, 2 retries) fixed multi-request hangs.
    - **Completed (cycles 200-227):** XML turn-format (0 format leaks vs ~5%),
      crash-safe atomic incremental save, `synth_watch.py` pipelined consumer.
      Generated + Kokoro-synthesized **5,452 LLM dialogues** (batch1 270 +
      batch2 1451 + batch3 3731). Combined with the original 9,075 →
      **14,527-dialogue corpus, ~150-160 hrs**.
    - This removed the data ceiling: it's now a throughput question, not a
      wall. (KALL-E's ~500h intelligibility threshold is reachable by more
      generation — though see v20's finding: data quantity is not the text
      blocker.)

18. **v20 — audio grafted onto Qwen2.5-0.5B: built, fully evaluated** (cycles 210-227)
    - The route to actual *knowledge*: v19's machinery works but its text is
      gibberish because a from-scratch model has none. `BACKBONE_PLAN.md`
      synthesized the Moshi and Qwen-Omni recipes. `DMelLM_v20` = Qwen2.5-0.5B
      backbone (494M) + new audio pieces (FrameEmbeddings, FlowHead/discrete
      head); text in/out **reuses Qwen's own embed_tokens + lm_head**. BPE
      dataloader puts Qwen tokens on the frame grid. Staged training (freeze
      → unfreeze). `fusion` (sum/learned) and `audio_head` (flow/discrete) modes.
    - **Evaluated across 3 configs** (sum/flow, learned/flow, learned/discrete;
      both stages each). Results:
      - **Turn-taking: works** — ~89-100% held-out.
      - **Audio: the flow head was the culprit.** A clean diagnostic — v17
        (from-scratch+flow) and v20 (Qwen+flow) BOTH produced a "frequency-
        scrubbing" texture; v20_groundtruth (real mel→vocoder) was clean;
        teacher-forced still scrubbed. The **discrete depth head** fixed it
        (user-confirmed "some kind of speech, not freq-scrubbing"). The 1M-param
        MLP flow head is under-built — revisit later.
      - **Text: gibberish in ALL 3 configs**, despite text loss dropping
        11→6.0→5.5→5.08. Not a fusion or head problem.
    - **The text finding (the real one):** confirmed by exhaustion — the text
      failure is **structural: frame-grid sparsity / token-rate mismatch.** Our
      dMel runs at ~62.5 Hz; text is ~3-4 Hz, so BPE tokens are spread ~1-every-
      8-frames with PAD between — Qwen can't language-model on that. The 2026
      literature (Moshi @12.5Hz, GLM-4-Voice @25Hz, TASTE/TASLA text-aligned
      tokens, Hume TADA @2-3fps 1:1) all converge on fixing exactly this rate
      mismatch. The dMel frame rate is tied to the HiFi-GAN vocoder (hop=256),
      so lowering it needs a new decode path — a real redesign, not a tweak.

19. **v16_xl — audio-only on the full 14.5k-dialogue corpus** (cycles 231-235)
    - User correction (cycle ~232): "idle isn't blocked" — running well-understood
      experiments on the bigger corpus is legitimate autonomous work, not a
      direction call. Retrained v16's audio-only dual-stream architecture on
      the full 14,527-dialogue corpus (~150-160h, via symlinks of the LLM npz
      into synth_dialogue). n_buffer 16384→120000; ckpt_dir dmel_lm_v16_xl;
      periodic atomic checkpointing every 2000 steps (cycle-226 lesson).
    - **Result: more data helped audio-only on every measurable axis** —
      apples-to-apples on the same 24-window held-out eval:
      | | turn agreement | Whisper logprob (5 clips) |
      |---|---|---|
      | v16 (3k dialogues) | 75.9% | -3.75 |
      | v16_xl (14.5k dialogues) | **79.9%** | **-2.98** |
    - Per-clip transcripts: v16's mostly multilingual gibberish vs v16_xl's
      two windows with clear English-shape ("The goal, when you're under
      your own. Mean give off is, what did you murder...", "You're not close
      to get what's on a sorta light you fake clocks..."). v16_xl
      also beats v11's -3.49 (the best previous audio-only baseline).
    - **Takeaway:** the bigger corpus genuinely improved the audio-only line.
      An earlier "more data hurt" reading from a methodology mismatch
      (different eval sequences) was wrong — once compared on the same eval,
      v16_xl is unambiguously better. Doesn't affect the v20 text finding
      (that's structural / token-rate), but the audio axis benefits from scale.

20. **v16_xxl — audio-only on DailyDialog + LLM combined corpus** (cycle 237)
    - Retrained v16's dual-stream architecture on 19,979 dialogues (14,527
      DailyDialog + 5,452 LLM-generated from batches 1-3). Required two
      plumbing fixes mid-cycle: (1) extended `dialogue_iterator` to pool
      across multiple `data_dir`s; (2) cast the in-RAM dialogue buffer to
      `uint8` after the 170k-window run OOM-killed at 63GB anon-rss with
      int64 storage (dMel codes are in [0, 80), so uint8 is lossless and
      8x cheaper). n_buffer 120k→170k, n_steps 20k→26k, ckpt_dir
      `dmel_lm_v16_xxl`. Final training loss 0.4906 in 27.9 min on L40S.
    - **Result: more data continues to help audio-only intelligibility.**
      Same 24-window held-out eval, same Whisper config:
      | | turn agreement | Whisper logprob (5 clips) |
      |---|---|---|
      | v16 (3k dialogues) | 75.9% | -3.75 |
      | v16_xl (14.5k dialogues) | 79.9% | -2.98 |
      | v16_xxl (19.9k dialogues) | **83.5%** | **-2.73** |
    - Per-clip transcripts: v16_xxl produced two near-coherent windows
      ("Oh no, I did students now, Flee. I love from him he to say it."
      at logprob -0.66, and "View for the event at sea with from safe
      for all day." at -0.93). Both per-clip logprobs are lower than
      anything any v16-family run produced before — clearly approaching
      intelligibility, still not there.
    - Caveat: assistant-active fraction dropped to 25.3% (GT ~50%). The
      model is under-generating speech; some of the turn-agreement gain
      comes from matching silence trivially. Worth profiling before
      crediting the +3.6pp fully.
    - **Takeaway:** every +5k dialogues of LLM-generated data has paid
      off on both turn-agreement and Whisper intelligibility. Linear
      extrapolation suggests another corpus doubling could push individual
      clips into Whisper-clean territory (logprob > -0.5), but coverage
      of the silence/active distribution needs fixing too.
    - **But — no comprehension.** Whispering both the held-out USER
      audio and the MODEL response side-by-side reveals v16_xxl makes
      English-shape sounds without responding to what was actually said:

      | clip | user said | model response |
      |---|---|---|
      | win0 | "...this is the lease." | "From the moon it is, maybe Mrs Evenwarnak calculating water..." |
      | win1 | "ABC Company, my name is Lucy. How can I help you?" | "Oh no, I did students now, Flee. I love from him he to say it." |
      | win2 | "...have to ask you to put in some more overtime." | "N subir" |
      | win3 | "Good morning sir. Is there a bank near here?" | "Saved by the Lunatics Told you about Celery..." |
      | win4 | "Hello, is your company advertising for administrative assistant?" | "View for the event at sea with from safe for all day." |

      The audio-only architecture has no path to semantic understanding —
      it only learned to *make speech-shaped sounds in the right rhythm*.
      Confirms that the v20-era finding (text bridge is the missing piece,
      not just more data) was correct: scaling audio-only further makes
      the speech sound more like English but can't bridge to comprehension.
      To get contextual replies we need the text/inner-monologue stream,
      which requires the token-rate redesign in [TOKEN_RATE_PLAN.md].

21. **v16_xxxl — warm-started on 25k combined corpus** (cycle 238)
    - Continued v16_xxl's training (no fresh re-init) on 14,527 DailyDialog
      + 10,794 LLM (batch1-4) = 25,321 dialogues. n_buffer 170k→220k,
      n_steps 15k (halved since warm-starting), `FRONTIER_INIT_CKPT` env
      var added to the trainer. Final loss 0.4802 in **12.9 min** (vs
      v16_xxl's 27.9 from-scratch).
    - **Biggest Whisper intelligibility jump yet:**
      | | turn agreement | Whisper logprob | best clip |
      |---|---|---|---|
      | v16_xl | 79.9% | -2.98 | — |
      | v16_xxl | 83.5% | -2.73 | -0.66 |
      | v16_xxxl | 81.4% | **-1.97** | **-0.64** |

      Three of five held-out clips below -1.0: "If you plunder be keep
      all gum is here to I" (-0.72), "That sounds really fit now. I'm
      sturdy get a font Needle Dillnitzer" (-0.64), "Any term of Montpaw
      can see, and their ring Ubi's there." (-0.92). Mean Whisper
      logprob improvement of +0.76 vs v16_xxl — more than the gap
      between v16 and v16_xl.
    - Turn agreement slightly regressed (-2pp). The warm-start + bigger
      corpus prioritized speech-shape fidelity over silence/active
      separation. Comprehension still absent (audio-only architecture).
    - **Takeaway:** warm-starting from a proven checkpoint is a major
      throughput multiplier (2x speed, better final result). The v16
      audio-only line is approaching individual-clip intelligibility
      but the architecture still can't bridge to semantic context — the
      token-rate redesign remains the blocker.

22. **v16_xxxxl + the LR-damage finding** (cycle 238)
    - Pushed corpus to **33,796 dialogues** (14,527 DailyDialog + 19,269
      LLM after batch4+5+5_partial+6, total LLM ~298h synth audio).
      Two runs, identical except for warm-start peak LR:
      | run | peak LR | turn agree | Whisper logprob | best clip |
      |---|---|---|---|---|
      | v16_xxxxl (default) | 3e-4 | 84.8% | -2.40 | -0.82 |
      | v16_xxxxl_lowlr | 1e-4 | 84.3% | **-1.50** | **-0.62** |

      Same data, same warm-start checkpoint, *just lower LR* — and
      Whisper logprob jumped +0.9 (best ever, +0.47 vs the previous
      record v16_xxxl -1.97). **4 of 5 clips below -1.0**: "Oh you
      drink, but a Clint with friend. You does a glad stall." (-0.62),
      "I used to crawl as in with hit look for two to look into and get
      to see you whe" (-0.74), "No problem, everybody print out as a
      one like Oakville Fleece at Winter." (-0.83), "They say, don't
      mourn the lies." (-0.91).
    - **The lesson:** warm-starting with the same LR schedule
      (3e-4 peak, 1200-step warmup) used for from-scratch training
      destroys some of the prior model's features before recovering.
      The 3e-4 run saw step-0 loss 0.46 climb to 0.51 during warmup,
      then crawl back. Lowering peak LR to 1e-4 avoided that detour and
      preserved the prior intelligibility almost intact while still
      learning the new data. Saved as `FRONTIER_LR` env var on the
      trainer for any future warm-start.
    - **Takeaway:** the v16 audio-only line is now genuinely close to
      individual-clip intelligibility (4/5 below -1.0 logprob, best
      clip -0.62 vs real LibriTTS reference -0.28).
    - **Walk-back on the "no comprehension" claim.** Checking each
      held-out window's USER vs MODEL transcript revealed one clearly
      contextually appropriate response: user said "I hate to do this
      to you, Alice, but I am going to have to ask you to put in some
      more overtime" → model started its reply with literally **"No
      problem"** before drifting into gibberish. 1/5 is not robust
      comprehension, but it *is* signal — and it contradicts the
      earlier blanket claim that audio-only can't get to context. What
      seems to be happening: at 25k+ dialogues, the model has seen
      apologetic-descending prosody followed by reassurance openers
      ("No problem" / "It's OK" / "Don't worry") thousands of times
      and is learning the acoustic `P(asst_audio | user_audio)`
      mapping for those response patterns — exactly the Moshi-style
      acoustic-to-acoustic semantics, no text bridge needed. The text
      bridge would let the model *know what it's saying* but the
      semantic-response shape can be learned from audio alone at
      sufficient scale.

23. **v16 r-series — the proper LR + scale sweep** (cycle 239, 2026-05-17)
    - Built an LLM endpoint bench (`bench_text_gen.py`) → tuned generation
      to 24 workers + cleaned pool: text-gen jumped from ~50 d/min to
      ~120 d/min sustained. Generated batches 10-19 = ~45k more dialogues
      → total LLM corpus 77,802 npz, combined with DailyDialog = 92k.
    - Spun A10G + L4 (g6.xlarge L4 at $0.35/hr spot, $0.80 on-demand)
      to parallelize Kokoro synth. 9-worker FP16 split-pool peaked
      at ~265 dialogues/min combined. Then the L40S disk filled to
      100% — compressed all npz in place float32 → int16 (data_dialogue
      updated to detect+rescale int16), saved 414 GB without losing data.
    - Found a **broken eval methodology**: original Whisper eval used
      multinomial sampling with no fixed seed → 1-2 point variance per
      run. Same ckpt evaluated -0.824, -2.698, -1.441 on three runs.
      Fixed with `torch.manual_seed(0)` in both eval scripts.
    - **r-series fixed-seed scoreboard** (300k buffer, 77k corpus unless
      noted, all warm-start where noted):

      | Run | Layers | Batch | LR peak | Init from | Loss | Turn | Whisper mean | Best clip |
      |-----|---|---|---|---|---|---|---|---|
      | r7 b320 | 16 | 320 | 1.6e-4 | v16_xxxxxl (43k) | 0.4357 | 84.1% | -1.487 | n/a |
      | r8 b256 | 16 | 256 | 1.4e-4 | r7 (74k) | 0.4348 | 82.5% | -0.898 | -0.724 |
      | r9 b320 | 16 | 320 | 1.6e-4 | r7 (77k) | 0.4355 | 70.5% | -1.339 | -0.613 |
      | r10 | 16 | 320 | 5e-5 | r7 (77k) | 0.4725 | 76.0% | -0.835 | n/a |
      | **r11** | 16 | 320 | 3e-5 | r10 (77k) | 0.4720 | 75.1% | **-0.811** | -0.761 |
      | r12 | 16 | 320 | 2e-5 | r11 (77k) | 0.4720 | 80.1% | -3.050 | n/a |
      | r13 (scratch) | 16 | 320 | 3e-4 | random (77k) | 0.4148 | 72.6% | -1.120 | -0.755 |
      | r14 | 16 | 320 | 3e-5 | r13 (77k) | 0.4141 | 76.2% | -1.722 | -0.757 |
      | r15 (scratch) | **24** | 192 | 3e-4 | random (77k) | 0.3894 | 72.6% | -1.728 | **-0.498** |
      | r16 | 24 | 192 | 3e-5 | r15 (77k) | **0.3879** | 75.9% | -3.184 | -0.553 |

    - **Key findings:**
      1. **Mean-Whisper SOTA: r11** at -0.811 — warm-chain from r7 at
         LR=3e-5. The cascaded low-LR-warm-start trick (r7 → r10 → r11)
         preserved r7's "clean English shape" bias while letting the
         model absorb more data.
      2. **Loss does NOT correlate with Whisper-intelligibility.**
         r16 has the lowest loss (0.3879) but Whisper -3.184. r11 has
         worse loss (0.4720) but best Whisper. Different basins of
         weight space; warm-start lineage encodes a Whisper-friendly
         bias that loss alone doesn't capture.
      3. **Bigger model (24 vs 16 layers) = wider variance.** r15/r16
         produced the best *individual* clips ever (-0.498, -0.553) but
         also catastrophic outliers (-5+ logprob) that wreck the mean.
         More capacity = both higher peaks and deeper valleys.
      4. **LR sweet spot for warm-chain is 3e-5.** Going lower (r12 at
         2e-5) the model doesn't move enough to adapt; going higher
         destroys the warm-start basin.
      5. **The from-scratch lineage and warm-start lineage live in
         different weight-space regions.** r14 (warm-chain from r13's
         from-scratch ckpt) didn't transfer the Whisper-clean bias.

    - **v16 architecture plateau hit.** Next real moves require a
      different architecture or much more data — the token-rate
      redesign documented in TOKEN_RATE_PLAN.md remains the
      comprehension blocker. Best v16 mean-Whisper = r11 at -0.811;
      best v16 single clip = r15 at -0.498 ("Now I'm doing me stock.
      Sure, what did you know?").

## Status: machinery works; the open problem is the text token-rate mismatch

Every architectural piece from the TML-Interaction blog is implemented and tested at small scale: dMel encoder-free input, 200ms micro-turn streaming, persistent KV, **both** discrete depth-head and flow-head output, hMLP visual stem, dual-stream dialogue with turn-taking, the unified text+2-audio stack, **and the Qwen-backbone graft (v20)**.

What works end-to-end: encoder-free audio modeling, 200ms streaming, dual-stream **turn-taking** (v16 89-94%, v19/v20 78-100%), and — with the discrete head — **speech-textured audio**. What does NOT work: **intelligible/coherent speech**, and the **text/inner-monologue stream**. v20 isolated the latter precisely — it is *not* a data-quantity problem (v19→v20 with 14k dialogues available, text still gibberish) and *not* a fusion-mechanism problem (3 configs tried); it is the **frame-rate / token-rate mismatch**, the documented central problem of speech-LMs. The next real move on the text axis is a token-rate redesign (lower the audio frame rate with a new vocoder/codec, or text-aligned tokenization). The architecture is validated; the token-rate representation is the wall.

## What didn't work

1. **Uniform-spread inner monologue** (v4, cycle 143). Distributing text characters evenly across audio frames made the text task trivial. Model memorized the regular PAD pattern. Audio loss got slightly worse from the wasted capacity.

2. **Turn-boundary marker for fake dialogue** (v5, cycle 144). Concatenating two different-speaker LibriTTS clips with an all-zero "boundary" frame: model ignored the marker. Paired t-test for "with boundary differs from no boundary" gave t = 0.08. Real conversation structure can't be faked with a single sentinel frame.

3. **Inner monologue with proper Whisper alignment** (v6/v7, cycles 145, 148). At 95M params + ≤23 hrs effective data, the text head ate parameter budget without paying back in audio quality. v7 (with v3's data scale) was ~2pp top-1 below v3. Text supervision worked for text prediction (top-1 24× chance) but didn't transfer to audio at our scale. Moshi reports NLL 4.36 → 2.77 from this technique — but at 7B params + 7M hrs pretraining.

4. **Real dialogue datasets via HF streaming** (cycle 144). Tried IVLLab/MultiDialog, BAAI/CS-Dialogue, ZiqiaoPeng/DualTalk_Dataset, snorbyte/world-audio-natural-conversations-sample. All failed: script-based datasets deprecated, gated, or wrong format. Pivoted to LibriTTS paired-speaker proxy (which then failed for a different reason — see v5).

## Architecture choices

| Decision | What we picked | Why |
|---|---|---|
| Audio tokenization | dMel (Bai 2024) | Encoder-free, paper-clean, no codec to train |
| Vocoder | SpeechBrain HiFi-GAN LibriTTS 16kHz | Free, matches our 80-mel/16kHz/hop=256 config |
| Backbone | Custom transformer with sum-of-per-channel-codes frame embedding | Parameter-efficient (80×80 codes → single dim) |
| Loss | Per-channel CE on next-frame, mean across channels | Standard, gives interpretable per-bin probability |
| Inference | Causal attention with KV cache, F.scaled_dot_product_attention | Matches the streaming pattern |
| Training | AdamW + cosine LR + bf16 | Standard; bf16 fits 215M model + 32k buffer on 46GB L40S |

## What we know now that TML's blog didn't say

- Their **encoder-free choice** (dMel + hMLP) is much easier to replicate than Moshi-style RVQ codecs
- The **200 ms micro-turn budget** is easy to meet at sub-1B scale; we hit 57 ms / 200 ms tick with massive headroom. The latency story is real
- **Data is the dominant lever** at small scale, by a wide margin. Even after model scales to 215M (v10), the v3 → v9 jump from data outweighs likely v9 → v10 jump from capacity. Their 7M hrs of pretraining isn't decoration
- **Multi-stream supervision needs proper alignment + proper scale.** Cheap structural hacks (uniform spread, sentinel frames) get ignored or degenerate the task

## Audio artifacts to listen to

All under `Documents/frontier_audio/`:

| Folder | What |
|---|---|
| `vocoder_ceiling/` | Real LibriTTS clip + HiFi-GAN reconstruction (vocoder quality reference) |
| `v3_audio/`, `v6_audio/`, `v7_audio/`, `v8_audio/`, `v9_audio/` | Same seed, model output via HiFi-GAN, each row of the table above |
| `v3_stream_demo/` | 6 seconds of streaming model output, 200 ms chunks concatenated |
| `v2_hifigan/` | Earlier model through HiFi-GAN (with interpolation), pre-v3 reference |

## Open paths if you want to continue

1. **Pretrained-text-LLM backbone.** v19 proved the unified architecture runs, but the inner-monologue text is gibberish because the from-scratch model has no language knowledge. The path to an actual *assistant* is to initialize the backbone from a pretrained text LLM (Qwen2.5-0.5B — Llama is gated) and train the dMel input + flow output + dialogue heads on top. This is the channel through which internet-text knowledge enters the model.

2. **More dialogue data beyond DailyDialog.** DailyDialog is exhausted at ~9k conversations (~79h). A second dialogue text corpus would push toward KALL-E's ~500h intelligibility threshold, and would likely close v19's gap to v16. Or generate with Dia (Nari Labs) / VibeVoice — 2026 models that do explicit multi-speaker conversation TTS. Also: more natural data with real interruptions / overlapping speech (current synthetic dialogues have clean gaps between turns).

3. **Chatterbox expressive tier.** A small expressive subset where um/uh/laughs render properly (Chatterbox-Turbo does; Kokoro doesn't). Pipeline built, not yet run at scale.

4. **Data lever — more LibriTTS.** Use train.other.500 (500 hrs but noisier) for full ~860 hrs available. Plus GigaSpeech/Common Voice.

5. **Inner monologue at scale.** v6/v7 showed the technique works for text prediction. To get audio benefit, we need either much more aligned data (1000+ hrs) or a much bigger model (1B+).

## Honest framing

We've built a working architectural prototype of TML's pattern, validated every individual design choice at small scale, and identified data as the rate-limiting factor on quality. We have NOT built a model that can hold a conversation, or even say recognizable words. That gap is not architectural — it's compute/data — and the path is well-understood.

The headline win is **the architecture, latency budget, and training recipe all work end-to-end on a single L40S in minutes-to-tens-of-minutes per experiment**. That's the foundation. Everything else is scale.
