"""Reference voice clips for Chatterbox voice cloning.

Chatterbox(-Turbo) has NO built-in voice IDs — `generate()` uses one
default voice unless you pass `audio_prompt_path` (a reference clip it
clones). Without that, a two-speaker dialogue comes out single-speaker.

This module generates two distinct reference clips with Kokoro (whose
`af_heart` / `am_adam` voices are clean and clearly distinct) and caches
them on disk. Both the TTS comparison script and the bulk dialogue
generator use these so speaker identity is consistent across backends.

Run directly (in the Kokoro/`frontier` env) to (re)build the clips:
    python ref_voices.py
"""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

SR = 24000
VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")

# (filename, Kokoro voice, neutral reference text). The text is long
# enough (~8-10s) to give Chatterbox a solid prosody/timbre sample.
REF_SPECS = [
    ("ref_a.wav", "af_heart",
     "Here is a short sample of my voice. I am speaking clearly and at "
     "a steady pace so the model can learn how I sound across a range "
     "of words and natural sentence rhythm."),
    ("ref_b.wav", "am_adam",
     "And this is the second speaker for the conversation. My voice is "
     "lower and has a different cadence, which keeps the two sides of "
     "the dialogue easy to tell apart."),
]


def ref_paths() -> list[str]:
    """Absolute paths to the two reference clips (no synthesis)."""
    return [os.path.join(VOICE_DIR, fn) for fn, _, _ in REF_SPECS]


def ensure_ref_voices(rebuild: bool = False) -> list[str]:
    """Return the two reference-clip paths, synthesizing them if missing."""
    paths = ref_paths()
    if not rebuild and all(os.path.exists(p) for p in paths):
        return paths

    os.makedirs(VOICE_DIR, exist_ok=True)
    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a")
    for (fn, voice, text), path in zip(REF_SPECS, paths):
        chunks = []
        for _, _, audio in pipeline(text, voice=voice):
            chunks.append(audio.cpu().numpy() if hasattr(audio, "cpu")
                          else np.asarray(audio))
        clip = np.concatenate(chunks).astype(np.float32)
        sf.write(path, clip, SR)
        print(f"[ref] {fn}: {len(clip)/SR:.1f}s ({voice})", flush=True)
    return paths


if __name__ == "__main__":
    ensure_ref_voices(rebuild=True)
    print(f"[ref] reference voices ready in {VOICE_DIR}/", flush=True)
