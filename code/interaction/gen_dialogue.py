"""Synthetic two-speaker dialogue generation: DailyDialog text + Kokoro TTS.

For each DailyDialog conversation (utterances alternating between two
speakers), synthesize each utterance with a per-speaker voice and lay the
result onto TWO PARALLEL audio tracks:
  - track_A: speaker-1 utterances at their time positions, silence elsewhere
  - track_B: speaker-2 utterances at their time positions, silence elsewhere

The two tracks together form the natural dual-stream structure TML's
architecture wants: at every moment, one stream carries speech and the
other carries silence (turn-taking), with occasional brief overlap if
we add it later.

Output: .npz files with track_a, track_b (both [N] float32, 24kHz),
plus the transcript and per-utterance timing.

This is REAL conversational structure — unlike v5's fake paired clips,
the turns actually respond to each other.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np


SR = 24000
GAP_S = 0.3  # silence gap between turns


def build_dialogues(max_dialogues: int, min_turns: int = 4, max_turns: int = 12,
                    skip: int = 0, split: str = "train"):
    """Group DailyDialog utterances into conversations.

    skip: number of qualifying dialogues to skip before collecting (lets
    us generate a disjoint extension beyond an earlier run).
    split: DailyDialog split — "train" for the corpus, "validation"/"test"
    for genuinely held-out eval data the model never trained on."""
    from datasets import load_dataset
    ds = load_dataset("benjaminbeilharz/better_daily_dialog", split=split,
                      streaming=True)
    current_id = None
    current = []
    out = []
    seen = 0
    for ex in ds:
        did = ex["dialog_id"]
        utt = ex["utterance"].strip()
        if did != current_id:
            if current and min_turns <= len(current) <= max_turns:
                seen += 1
                if seen > skip:
                    out.append(current)
                    if len(out) >= max_dialogues:
                        break
            current = []
            current_id = did
        if utt:
            current.append(utt)
    return out


def synth_dialogue(pipeline, utterances, voice_a, voice_b):
    """Synthesize a dialogue → (track_a, track_b, timing).

    Odd-indexed utterances (0,2,4..) = speaker A; even = speaker B.
    Both tracks have identical total length; each speaker's track has
    their audio at the right offset and zeros elsewhere.
    """
    segments = []  # (speaker, audio_np)
    for i, utt in enumerate(utterances):
        voice = voice_a if i % 2 == 0 else voice_b
        speaker = "A" if i % 2 == 0 else "B"
        chunks = []
        for gs, ps, audio in pipeline(utt, voice=voice):
            chunks.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
        if chunks:
            segments.append((speaker, np.concatenate(chunks).astype(np.float32)))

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
        if speaker == "A":
            track_a[pos:end] = audio
        else:
            track_b[pos:end] = audio
        timing.append({"speaker": speaker, "start": pos / SR, "end": end / SR})
        pos = end + len(gap)
    return track_a, track_b, timing


def main():
    n_dialogues = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/synth_dialogue"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[gen] building {n_dialogues} dialogues from DailyDialog...", flush=True)
    dialogues = build_dialogues(n_dialogues)
    print(f"[gen] got {len(dialogues)} dialogues "
          f"(avg {sum(len(d) for d in dialogues)/max(1,len(dialogues)):.1f} turns)",
          flush=True)

    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a")
    voice_a, voice_b = "af_heart", "am_adam"

    t0 = time.time()
    for i, utts in enumerate(dialogues):
        track_a, track_b, timing = synth_dialogue(pipeline, utts, voice_a, voice_b)
        if track_a is None:
            continue
        dur = len(track_a) / SR
        np.savez(
            os.path.join(out_dir, f"dialogue_{i:04d}.npz"),
            track_a=track_a, track_b=track_b,
            transcript="\n".join(utts),
            timing=str(timing),
        )
        # Also save a mixed wav for listening (sum of both tracks)
        if i < 4:
            import soundfile as sf
            mixed = track_a + track_b
            sf.write(os.path.join(out_dir, f"dialogue_{i:04d}_mixed.wav"), mixed, SR)
        print(f"[gen] {i}: {len(utts)} turns, {dur:.1f}s", flush=True)

    print(f"[gen] done {len(dialogues)} dialogues in {time.time()-t0:.0f}s "
          f"→ {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
