# Backbone graft plan — Qwen2.5-0.5B as the interaction-model backbone

## Why this is the next milestone

v19 proved the unified architecture *trains and runs autoregressively* — but
its inner-monologue text is gibberish (`"yo' do . wh"`) because a from-scratch
215M model has **no language knowledge**. It learned the *machinery* of
turn-taking and audio modeling, not words, facts, or reasoning.

The only way knowledge enters the model is a **pretrained text LLM backbone**.
This is what Moshi and Qwen-Omni both do. Our v1–v19 line deliberately went
from-scratch to validate the architecture cleanly; that's done. The graft is
the step that turns "the machinery works" into "it can be coherent."

## Two reference recipes

**Moshi** (kyutai, 2410.00037) — closest to us, *encoder-free*:
- Temporal Transformer **initialized from** the Helium text LLM's weights;
  new audio pieces randomly initialized.
- Audio tokens fed as **summed embeddings** — exactly what our `FrameEmbedding`
  already does.
- Anti-forgetting: trains **half the time on pure text batches** with a
  separate optimizer state.
- Inner monologue (joint text+audio) — we already do this.

**Qwen2.5-Omni** (2503.20215) — *encoder-based*, staged:
- Keeps the text LLM frozen; bolts on an audio encoder + adapter.
- Stage 1: **freeze LLM**, train only encoder/adapter to map into the LLM's
  representation space. Stage 2: unfreeze everything. Stage 3: long-context.

**Our choice:** we're encoder-free (dMel summed embeddings), so Moshi is the
architectural template — but at 0.5B and ~tens-of-hours of data, Qwen-Omni's
**staged freeze-then-unfreeze** is the safer training recipe. Combine both:
Moshi's init-from-text + Qwen's staged freezing + Moshi's text-replay.

## Concrete wiring

Backbone: **Qwen2.5-0.5B-Instruct** — hidden 896, 24 layers, 14 heads,
2 KV heads, vocab 151936, RoPE, 32k context. `qwen_stream_smoke.py` already
confirmed it sustains the 200ms streaming-KV cadence.

Per-frame input (replaces v18b's hand-built `Block` stack with Qwen's decoder):
```
h_t =  qwen_embed(asst_text_token_t)              # Qwen's OWN text embedding
     + frame_emb_user(user_audio_codes_t)  + role_user
     + frame_emb_asst(asst_audio_codes_t)  + role_asst
```
- `frame_emb_*`: new `FrameEmbedding` (sum of 80 per-channel dMel code
  embeddings) projecting to **896** (not v18b's 1024) — randomly init, must
  learn to land in Qwen's embedding space.
- `role_user/asst`: new learned 896-vectors.
- Positions: Qwen's native RoPE — no separate `pos` embedding.

**The key realization — the text stream switches to Qwen's tokenizer.**
v1–v19 used a 40-char tokenizer (right for from-scratch frame-aligned text).
With a Qwen backbone, the inner-monologue text MUST use **Qwen's BPE tokenizer
and Qwen's embedding table** — otherwise the text stream never connects to
Qwen's language knowledge, and the whole point is lost. This means reworking
`data_dialogue_text.py`'s per-frame text alignment to place BPE tokens (not
chars) on the frame grid. Open question: BPE tokens are coarser than chars —
alignment granularity needs thought (likely: one BPE token per N frames,
PAD elsewhere, same as now but coarser).

Output heads, from Qwen's final hidden state:
- **Audio:** new `FlowHead` (from `flow_head.py`, v17) — continuous mel,
  TML-faithful. Randomly init.
- **Text:** reuse **Qwen's own tied `lm_head`** — its 151936-way head already
  knows language. Don't add a new text head.

## Staged training recipe

**Stage 1 — freeze the backbone.** Freeze all Qwen weights. Train only the
new pieces: `frame_emb_user`, `frame_emb_asst`, `role_*`, `FlowHead`. The new
audio pathway learns to "speak Qwen's language" without disturbing the
pretrained weights. Loss = flow_loss + text_loss (text_loss via Qwen's frozen
lm_head — teaches the audio context to predict the right words).

**Stage 2 — unfreeze at low LR.** Unfreeze the backbone, LR ~10x lower than
Stage 1. Mix in **pure-text batches** (Moshi's trick) — a fraction of steps on
plain text with a separate loss path — to prevent catastrophic forgetting of
Qwen's language ability. This is where audio and text genuinely fuse.

Data: the ~79h Kokoro corpus + the scaling LLM-generated dialogue corpus
(task #36). Per-frame text alignment regenerated with Qwen BPE tokens.

## Risks / unknowns

- **0.5B is small.** Qwen2.5-0.5B has real but limited knowledge. It's the
  right *starting* size (fits L40S, fast iteration); a later jump to 1.5B/3B
  is the scale lever once the graft is proven.
- **Catastrophic forgetting** in Stage 2 — text-replay mitigates but needs
  monitoring (eval Qwen's text perplexity before/after).
- **BPE-vs-frame alignment** — coarser tokens on the frame grid; may need a
  short adapter or a different placement scheme.
- **Does knowledge actually surface at this data scale?** Moshi used 7B params
  + 7M hours. We're testing whether the *pattern* holds at hobby scale — the
  honest framing the whole workstream has kept.

## Implementation plan (files)

1. `train_dmel_lm_v20.py` — `DMelLM_v20`: loads `Qwen2.5-0.5B-Instruct` via
   HF `AutoModelForCausalLM`, wraps it — new `FrameEmbedding`s feed
   `inputs_embeds`, `FlowHead` + Qwen `lm_head` on the output. Stage-1 freeze
   logic (a `--stage` arg).
2. `data_dialogue_text_bpe.py` — `data_dialogue_text.py` variant emitting Qwen
   BPE tokens on the frame grid instead of 40-char codes.
3. `gen_v20.py` — eval, mirroring `gen_v19.py`: held-out turn-taking + decode
   the inner-monologue text with Qwen's tokenizer (should now be *real words*).
4. Reuse unchanged: `dmel.py`, `flow_head.py`, `hifigan_ceiling.py`.

## Success criterion

The inner-monologue text, decoded with Qwen's tokenizer, produces **real
English words** on held-out dialogue — not the char-level gibberish v19
produced — while turn-taking stays at or above v19's 78%. That's the proof
that grafting surfaced the backbone's language knowledge.
