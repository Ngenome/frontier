"""Test Chatterbox-TURBO — the variant with native paralinguistic tags
([laugh], [chuckle], [cough]). Runs in the isolated `chatterbox` env."""
import time
import torch
import torchaudio

import perth
if getattr(perth, "PerthImplicitWatermarker", None) is None:
    class _Noop:
        def apply_watermark(self, wav, sample_rate=None, **kw): return wav
        def get_watermark(self, *a, **kw): return None
    perth.PerthImplicitWatermarker = _Noop

from chatterbox.tts_turbo import ChatterboxTurboTTS


def main():
    print("loading chatterbox-turbo...", flush=True)
    model = ChatterboxTurboTTS.from_pretrained(device="cuda")
    samples = [
        ("plain", "Hello there. So I was thinking maybe we could go for a walk later."),
        ("laugh", "That is the funniest thing I have heard all day! [laugh]"),
        ("chuckle", "Yeah, I know what you mean [chuckle], it happens to everyone."),
        ("cough", "Sorry, excuse me [cough], where were we?"),
        ("mixed", "Well, um, I am not sure [chuckle]. Maybe, uh, we should wait and see."),
    ]
    for name, text in samples:
        t0 = time.time()
        wav = model.generate(text)
        dt = time.time() - t0
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        dur = wav.shape[-1] / model.sr
        torchaudio.save(f"/tmp/cbturbo_{name}.wav", wav.cpu(), model.sr)
        print(f"  {name}: {dur:.1f}s in {dt:.1f}s (RTF {dt/dur:.2f}) sr={model.sr}",
              flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
