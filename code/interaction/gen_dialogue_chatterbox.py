"""Expressive-tier dialogue generation: DailyDialog + disfluency + Chatterbox-Turbo.

This is the expressive tier of the data pipeline. Kokoro
(gen_dialogue_parallel.py) generates the BULK — fast, clean, two-speaker.
This script generates a smaller EXPRESSIVE subset: disfluency markers
injected into the text (um/uh/restarts/[laugh]/...), then synthesized
with Chatterbox-Turbo which actually renders the paralinguistic tags.

Output format matches gen_dialogue.py exactly — .npz with parallel
track_a / track_b — so the two tiers are interchangeable to the trainer.

Runs in the isolated `chatterbox` conda env (NOT `frontier` — installing
chatterbox-tts there downgrades torch/transformers/numpy). That env has
no HuggingFace `datasets`, so the raw dialogue text is built separately
by build_dialogue_text.py (in `frontier`) and passed in as JSON.

Usage:
  python gen_dialogue_chatterbox.py <text_json> <out_dir>

The text JSON is produced by build_dialogue_text.py — {"skip", "dialogues"}.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import soundfile as sf

# perth watermarker resolves to None in this build — patch before import
import perth
if getattr(perth, "PerthImplicitWatermarker", None) is None:
    class _Noop:
        def apply_watermark(self, wav, sample_rate=None, **kw): return wav
        def get_watermark(self, *a, **kw): return None
    perth.PerthImplicitWatermarker = _Noop

import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

from gen_dialogue import SR, GAP_S
from disfluency import inject_dialogue
from ref_voices import ref_paths


def _resampler(src_sr, dst_sr):
    import torchaudio
    return torchaudio.transforms.Resample(src_sr, dst_sr)


def synth_dialogue_cb(model, utterances, voice_a, voice_b, resample=None):
    """Synthesize one dialogue with Chatterbox-Turbo → (track_a, track_b, timing).

    Odd-indexed utterances (0,2,4..) = speaker A; even = speaker B, same
    convention as gen_dialogue.synth_dialogue. Each speaker is a distinct
    cloned voice via audio_prompt_path.
    """
    segments = []  # (speaker, audio_np at SR)
    for i, utt in enumerate(utterances):
        voice = voice_a if i % 2 == 0 else voice_b
        speaker = "A" if i % 2 == 0 else "B"
        wav = model.generate(utt, audio_prompt_path=voice)
        if wav.dim() == 2:
            wav = wav.squeeze(0)
        if resample is not None:
            wav = resample(wav.cpu())
        arr = wav.cpu().numpy().astype(np.float32)
        segments.append((speaker, arr))

    if not segments:
        return None, None, None

    gap = np.zeros(int(GAP_S * SR), dtype=np.float32)
    total_len = sum(len(a) for _, a in segments) + len(gap) * (len(segments) - 1)
    track_a = np.zeros(total_len, dtype=np.float32)
    track_b = np.zeros(total_len, dtype=np.float32)
    timing = []
    pos = 0
    for speaker, audio in segments:
        end = pos + len(audio)
        (track_a if speaker == "A" else track_b)[pos:end] = audio
        timing.append({"speaker": speaker, "start": pos / SR, "end": end / SR})
        pos = end + len(gap)
    return track_a, track_b, timing


def main():
    text_json = sys.argv[1] if len(sys.argv) > 1 else "data/dialogue_text.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/synth_dialogue_cb"
    os.makedirs(out_dir, exist_ok=True)

    voice_a, voice_b = ref_paths()
    for p in (voice_a, voice_b):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"missing reference voice {p}; run ref_voices.py in the "
                "Kokoro/frontier env first")

    with open(text_json) as f:
        blob = json.load(f)
    skip = blob["skip"]
    raw = blob["dialogues"]
    # Inject disfluency into the text — Chatterbox-Turbo renders the tags.
    # Seed by global index so it's reproducible and disjoint per slice.
    dialogues = [inject_dialogue(d, seed=skip + i) for i, d in enumerate(raw)]
    print(f"[cb] {len(dialogues)} disfluent dialogues (skip={skip}), "
          f"loading Chatterbox-Turbo...", flush=True)

    model = ChatterboxTurboTTS.from_pretrained(device="cuda")
    resample = None if model.sr == SR else _resampler(model.sr, SR)

    t0 = time.time()
    for i, utts in enumerate(dialogues):
        gidx = skip + i
        track_a, track_b, timing = synth_dialogue_cb(
            model, utts, voice_a, voice_b, resample)
        if track_a is None:
            continue
        np.savez(
            os.path.join(out_dir, f"dialogue_{gidx:05d}.npz"),
            track_a=track_a, track_b=track_b,
            transcript="\n".join(utts), timing=str(timing),
        )
        if i < 4:
            sf.write(os.path.join(out_dir, f"dialogue_{gidx:05d}_mixed.wav"),
                     track_a + track_b, SR)
        dur = len(track_a) / SR
        print(f"[cb] {gidx}: {len(utts)} turns, {dur:.1f}s "
              f"({(time.time()-t0)/(i+1):.1f}s/dialogue)", flush=True)

    print(f"[cb] done {len(dialogues)} dialogues in {time.time()-t0:.0f}s → {out_dir}/",
          flush=True)


if __name__ == "__main__":
    main()
