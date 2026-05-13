"""Calibration: what does Whisper output on (a) pure noise, (b) real seed?"""
import torch
import torchaudio
import numpy as np
import whisper

from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


def transcribe(model, audio_np, label):
    r = model.transcribe(audio_np, language="en", verbose=None,
                          condition_on_previous_text=False)
    text = r["text"].strip()
    lp = (sum(s.get("avg_logprob", 0) for s in r.get("segments", []))
          / max(1, len(r.get("segments", []))))
    print(f"  {label}: text={text!r}  avg_logprob={lp:.3f}", flush=True)
    return text, lp


def main():
    device = "cuda"
    wm = whisper.load_model("small", device=device)
    voc = load_hifigan(device)
    dmel_cfg = DMelConfig.hifigan_compatible()

    # 1. Pure white noise
    np.random.seed(0)
    noise = 0.3 * np.random.randn(16000 * 3).astype(np.float32)
    print(f"\n--- White noise (3s) ---")
    transcribe(wm, noise, "noise")

    # 2. Silence
    silence = np.zeros(16000 * 3, dtype=np.float32)
    print(f"\n--- Silence (3s) ---")
    transcribe(wm, silence, "silence")

    # 3. Real LibriTTS audio (3s) via fixed pipeline
    print(f"\n--- Real LibriTTS through fixed pipeline ---")
    it = dmel_iterator(window_frames=160, device=device,
                       dmel_cfg=dmel_cfg,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    codes = next(it)  # 160 frames = 2.56s
    log_mel = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
    with torch.no_grad():
        wav = voc.decode_batch(log_mel.squeeze(0))
    if wav.dim() == 3: wav = wav.squeeze(1)
    transcribe(wm, wav.squeeze().cpu().float().numpy(), "real_pipeline")

    # 4. Random dMel codes (uniform), decoded
    print(f"\n--- Uniform-random dMel codes ---")
    rand_codes = torch.randint(0, 80, (188, 80)).cuda()
    log_mel = dmel_codes_to_hifigan_ln_mel(rand_codes, dmel_cfg)
    with torch.no_grad():
        wav = voc.decode_batch(log_mel.squeeze(0))
    if wav.dim() == 3: wav = wav.squeeze(1)
    transcribe(wm, wav.squeeze().cpu().float().numpy(), "random_codes")


if __name__ == "__main__":
    main()
