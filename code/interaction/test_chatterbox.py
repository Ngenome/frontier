"""Test Chatterbox TTS — runs in the isolated `chatterbox` conda env."""
import time
import torch
import torchaudio

# Work around broken perth watermarker (resolves to None in this build).
import perth
if getattr(perth, "PerthImplicitWatermarker", None) is None:
    class _NoopWatermarker:
        def apply_watermark(self, wav, sample_rate=None, **kw):
            return wav
        def get_watermark(self, *a, **kw):
            return None
    perth.PerthImplicitWatermarker = _NoopWatermarker

from chatterbox.tts import ChatterboxTTS


def main():
    print("loading chatterbox...", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    samples = [
        ("plain", "Hello there. So I was thinking maybe we could go for a walk later."),
        ("laugh", "That is so funny. [laugh] I really did not expect that to happen."),
        ("hesit", "Well, um, I am not really sure. I think, uh, maybe we should wait."),
        ("emote", "I cannot believe you did that! This is absolutely amazing news!"),
    ]
    for name, text in samples:
        t0 = time.time()
        wav = model.generate(text)
        dt = time.time() - t0
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        dur = wav.shape[-1] / model.sr
        torchaudio.save(f"/tmp/chatterbox_{name}.wav", wav.cpu(), model.sr)
        print(f"  {name}: {dur:.1f}s audio in {dt:.1f}s (RTF {dt/dur:.2f}) sr={model.sr}",
              flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
