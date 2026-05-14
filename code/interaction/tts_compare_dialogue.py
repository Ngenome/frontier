"""Synthesize the SAME full dialogue with Kokoro vs Chatterbox for A/B.

Runs in whichever env is active — pass 'kokoro' or 'chatterbox' as argv[1].
Output: a full multi-turn dialogue mixed wav, sizeable (~30-60s).

Same dialogue text, same speaker assignment, so the only variable is the
TTS model.
"""
import os
import sys
import numpy as np
import soundfile as sf

SR_OUT = 24000
GAP = np.zeros(int(0.3 * SR_OUT), dtype=np.float32)

# A fixed dialogue (DailyDialog-style) with light disfluency for the
# expressive models to show off. Speaker A even, speaker B odd.
DIALOGUE = [
    "Hey, did you catch the game last night?",
    "Oh, um, no I actually missed it. Was it good?",
    "It was incredible! They won in the last minute.",
    "No way. [laugh] I cannot believe I slept through that.",
    "You should have seen it. Everyone was on their feet.",
    "Well, uh, I will definitely watch the next one.",
    "You better. I will hold you to that.",
    "Deal. So, what are you doing this weekend?",
]


def synth_kokoro():
    from kokoro import KPipeline
    p = KPipeline(lang_code="a")
    voices = ["af_heart", "am_adam"]
    segs = []
    for i, line in enumerate(DIALOGUE):
        # Kokoro doesn't render [laugh] — strip the tags
        clean = line.replace("[laugh]", "").replace("  ", " ").strip()
        chunks = []
        for _, _, audio in p(clean, voice=voices[i % 2]):
            chunks.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
        if chunks:
            segs.append(np.concatenate(chunks).astype(np.float32))
    return segs


def synth_chatterbox():
    import perth
    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        class _Noop:
            def apply_watermark(self, wav, sample_rate=None, **kw): return wav
            def get_watermark(self, *a, **kw): return None
        perth.PerthImplicitWatermarker = _Noop
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    from ref_voices import ref_paths
    model = ChatterboxTurboTTS.from_pretrained(device="cuda")
    # Chatterbox has no built-in voice IDs — clone two distinct speakers
    # from reference clips so the dialogue isn't single-speaker.
    voices = ref_paths()
    for p in voices:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"missing reference voice {p}; run ref_voices.py in the "
                "Kokoro env first")
    segs = []
    for i, line in enumerate(DIALOGUE):
        # chatterbox renders [laugh] etc.; audio_prompt_path picks speaker
        wav = model.generate(line, audio_prompt_path=voices[i % 2])
        if wav.dim() == 2:
            wav = wav.squeeze(0)
        arr = wav.cpu().numpy().astype(np.float32)
        # chatterbox sr may differ; resample to SR_OUT if needed
        if model.sr != SR_OUT:
            import torchaudio
            arr = torchaudio.transforms.Resample(model.sr, SR_OUT)(
                torch.from_numpy(arr)).numpy()
        segs.append(arr)
    return segs


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "kokoro"
    out_path = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/dialogue_{backend}.wav"
    print(f"[tts-cmp] backend={backend}", flush=True)
    import time
    t0 = time.time()
    if backend == "kokoro":
        segs = synth_kokoro()
    elif backend == "chatterbox":
        segs = synth_chatterbox()
    else:
        raise ValueError(backend)
    # Concatenate with gaps
    out = []
    for s in segs:
        out.append(s)
        out.append(GAP)
    mixed = np.concatenate(out)
    sf.write(out_path, mixed, SR_OUT)
    dur = len(mixed) / SR_OUT
    print(f"[tts-cmp] {backend}: {len(segs)} turns, {dur:.1f}s, "
          f"synth in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
