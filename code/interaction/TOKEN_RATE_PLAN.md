# Token-rate redesign plan — fixing the text/speech blocker

## The problem (what v20 proved)

v20 grafted audio onto Qwen2.5-0.5B. Turn-taking works; audio works (discrete
head). **Text is gibberish in all 3 configs tried** — and it's not a fusion
bug, not a data-quantity bug (14.5k-dialogue corpus available, didn't matter),
not the audio head. It is the **token-rate mismatch**:

- dMel runs at **62.5 Hz** (`hifigan_compatible()`: hop 256 @ 16 kHz)
- text is **~3-4 Hz** (BPE tokens of spoken words)
- → text is spread ~1 token every ~16-20 audio frames, PAD between

Qwen is a text LM — it predicts text from *dense, contiguous* text. Diluted
1-in-20 across an audio grid, it can't language-model on it. This is THE
documented central problem of speech-LMs (2026 literature: Moshi @12.5Hz,
GLM-4-Voice @25Hz, TASTE/TASLA, Hume TADA @2-3fps — all converge on fixing it).

## The constraint

dMel's frame rate is `sample_rate / hop_length`. Lower frame rate = bigger hop.
But the decode path — the pretrained SpeechBrain HiFi-GAN — is **locked to
hop=256**: its upsampling stack multiplies time by exactly 256. Change the hop
and the vocoder breaks. dMel + HiFi-GAN are a matched pair; the frame rate
can't move without changing the decode path. So this is a back-half-of-the-
pipeline redesign, not a config tweak.

## The 2026 landscape

The field's answer is **low-frame-rate neural codecs** — they replace the
dMel-encode + HiFi-GAN-decode pair entirely and operate natively at ~12.5-25 Hz:

- **LFSC** (NVIDIA, in NeMo) — 21.5 fps, FSQ + adversarial, HiFi-GAN-based
  decoder, *explicitly designed for fast speech-LLM training*.
- **DualCodec** (open-source, Amphion toolkit, released checkpoints) — 12.5/25 Hz,
  dual-stream (semantic + acoustic).
- **FlexiCodec** (open-source, Amphion, released checkpoints) — dynamic frame
  rate, decodes mel via a Vocos vocoder.
- Key data point: a DAC retrained for 12.5 Hz beat the 25 Hz version at the
  same bitrate — *lower frame rate + more quantization layers wins*.

Alternative direction — **text-aligned tokenization** (TASTE/TASLA): construct
audio tokens 1:1 with text tokens, eliminating the mismatch by construction.
Most elegant, most invasive.

## Options for us, ranked by tractability

**A — Swap dMel+HiFi-GAN for an off-the-shelf low-frame-rate codec.** ⭐ recommended
Use a pretrained open codec (DualCodec or FlexiCodec from Amphion; or LFSC).
It replaces *both* the tokenizer and the vocoder in one move, and operates at
~12.5-25 Hz natively — text is no longer diluted.
- *Why most tractable:* pretrained + includes its own decoder. No codec to
  train ourselves.
- *Tradeoff:* we lose "encoder-free." But that aesthetic was always a *means*
  ("no codec to train") to an end — and v20 proved encoder-free-at-62.5Hz
  cannot carry a text stream. A *pretrained* codec still means "no codec
  training for us"; we just use someone else's. The spirit survives; the
  62.5 Hz does not.
- *Scope:* re-encode the 14.5k-dialogue corpus with the new codec; swap the
  model's audio-in embedding + audio-out head to the codec's token space;
  adjust the dataloader. The Qwen backbone, dual-stream design, dialogue
  structure, BPE text stream — **all transfer unchanged.**

**B — Lower the dMel hop, train a matching vocoder.**
Keep dMel (raise `hop_length` to ~640 → 25 Hz, or ~1280 → 12.5 Hz), train a
new HiFi-GAN at that hop.
- *Cost:* training a vocoder is real work; and a *coarse raw mel* at 12.5 Hz
  loses time resolution — this is exactly why the field trains learned codecs
  instead of just using coarse mel. Likely a worse version of A for more effort.

**C — Text-aligned tokenization (TASTE/TASLA).**
Make audio tokens 1:1 with text tokens.
- *Cost:* a fundamentally different tokenizer architecture, needs training,
  research-grade code. Most elegant end state, highest effort.

## Recommendation

**Option A.** Concretely:
1. Evaluate DualCodec / FlexiCodec / LFSC — pick one with a working pretrained
   checkpoint, a clean encode→tokens→decode path, and ~12.5-25 Hz.
2. Re-encode the existing 14.5k-dialogue corpus into the new codec's tokens.
3. `v21`: same DMelLM_v20 architecture (Qwen backbone, dual-stream, BPE text,
   staged training) — only the audio-in `FrameEmbedding` and the audio-out
   head change to the codec's token space.
4. Eval: the success criterion is unchanged — inner-monologue text decodes to
   **real English** while turn-taking holds.

## Honest scope note

This is a genuine redesign of the audio representation — re-encoding the
corpus, new audio in/out, new dataloader, a new vocoder dependency. It is not
a weekend tweak. But it is *the* thing standing between "the machinery works"
and "coherent text" — and everything else we built (the Qwen graft, the
dialogue data, the training recipe) carries straight over. The architecture is
validated; this swaps the one component v20 proved is the wall.
