"""Establish vocoder quality ceiling with SpeechBrain HiFi-GAN.

Question we want answered: how much of the bad audio quality in our
dMel→Griffin-Lim path is the vocoder vs. the model? This script
extracts a clip from LibriTTS-R test, computes its mel-spectrogram
using HiFi-GAN's expected config (hop=256, win=1024, 16kHz, 80 mels),
then decodes back via HiFi-GAN. This is the QUALITY CEILING for any
80-bin 16kHz mel-based vocoder. If our model could perfectly predict
mel codes, output would match this.

Then we A/B against the existing Griffin-Lim path. The difference
between these two = the vocoder gap. The difference between either
and the model-generated continuation = the model gap.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import torch
import torchaudio

# HiFi-GAN's expected mel config (from speechbrain/tts-hifigan-libritts-16kHz)
@dataclass(frozen=True)
class HiFiGanMelConfig:
    sample_rate: int = 16000
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    power: float = 1.0  # amplitude (not power)
    normalized: bool = False
    mel_scale: str = "slaney"
    norm: str = "slaney"


def load_hifigan(device: str = "cuda"):
    """Load the SpeechBrain HiFi-GAN. Returns the vocoder object."""
    from speechbrain.inference.vocoders import HIFIGAN
    print(f"[hifigan] loading speechbrain/tts-hifigan-libritts-16kHz...", flush=True)
    vocoder = HIFIGAN.from_hparams(
        source="speechbrain/tts-hifigan-libritts-16kHz",
        savedir="pretrained_models/tts-hifigan-libritts-16kHz",
        run_opts={"device": device},
    )
    return vocoder


def mel_for_hifigan(wav: torch.Tensor, cfg: HiFiGanMelConfig, device: str = "cuda"):
    """Extract HiFi-GAN-compatible mel-spectrogram from a waveform.
    Returns [1, n_mels, n_frames] log-magnitude spec.
    """
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav = wav.to(device)
    mel_t = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
        n_mels=cfg.n_mels,
        power=cfg.power,
        normalized=cfg.normalized,
        norm=cfg.norm,
        mel_scale=cfg.mel_scale,
    ).to(device)
    mel = mel_t(wav)  # [1, 80, T]
    # SpeechBrain HiFi-GAN expects log10-compressed mel.
    log_mel = torch.log(mel.clamp_min(1e-5))
    return log_mel


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v2/hifigan_ceiling"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[hifigan] device={device}", flush=True)
    vocoder = load_hifigan(device)
    cfg = HiFiGanMelConfig()

    # Pull one test clip
    from data_libritts import dmel_iterator, LibriTTSConfig
    from dmel import DMel, DMelConfig
    print(f"[hifigan] fetching test clip from LibriTTS-R test.clean...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    # We need the raw waveform too, not just dMel codes. Roll our own loader:
    from datasets import load_dataset
    ds = load_dataset(data_cfg.repo_id, data_cfg.config_name,
                      split=data_cfg.split, streaming=True)
    example = next(iter(ds))
    audio = example[data_cfg.audio_column]
    raw_wav = torch.from_numpy(audio["array"]).float()
    orig_sr = audio["sampling_rate"]
    if orig_sr != cfg.sample_rate:
        rs = torchaudio.transforms.Resample(orig_sr, cfg.sample_rate)
        raw_wav = rs(raw_wav)
    # Trim to a few seconds for fairness
    target_len = cfg.sample_rate * 4  # 4s
    if raw_wav.shape[-1] > target_len:
        raw_wav = raw_wav[:target_len]
    raw_wav = raw_wav.to(device)
    print(f"[hifigan] clip: {raw_wav.shape[-1]/cfg.sample_rate:.2f}s "
          f"({raw_wav.shape[-1]} samples)", flush=True)

    # Save the original as the reference
    torchaudio.save(os.path.join(out_dir, "original.wav"),
                    raw_wav.cpu().unsqueeze(0), cfg.sample_rate)

    # === PATH 1: HiFi-GAN ceiling ===
    print(f"[hifigan] computing HiFi-GAN mel...", flush=True)
    log_mel = mel_for_hifigan(raw_wav, cfg, device)
    print(f"[hifigan] mel shape: {tuple(log_mel.shape)}", flush=True)
    print(f"[hifigan] decoding via HiFi-GAN...", flush=True)
    t0 = time.time()
    with torch.no_grad():
        waveform = vocoder.decode_batch(log_mel.squeeze(0))  # [1, samples]
    print(f"[hifigan] decode time: {time.time()-t0:.2f}s", flush=True)
    print(f"[hifigan] output shape: {tuple(waveform.shape)}", flush=True)
    if waveform.dim() == 3:
        waveform = waveform.squeeze(1)
    torchaudio.save(os.path.join(out_dir, "hifigan_ceiling.wav"),
                    waveform.cpu().float(), cfg.sample_rate)

    # === PATH 2: Griffin-Lim equivalent (our dMel decode) ===
    print(f"[hifigan] running comparison Griffin-Lim path...", flush=True)
    dmel = DMel(DMelConfig(), device=device)
    codes = dmel.encode(raw_wav)
    gl_wav = dmel.decode(codes)
    torchaudio.save(os.path.join(out_dir, "griffinlim_dmel.wav"),
                    gl_wav.cpu().float(), DMelConfig().sample_rate)

    print(f"\n[hifigan] DONE. Three files in {out_dir}:", flush=True)
    print(f"  original.wav            — the actual LibriTTS test clip", flush=True)
    print(f"  hifigan_ceiling.wav     — best a HiFi-GAN can do with this", flush=True)
    print(f"                            audio's mel-spec at the right config", flush=True)
    print(f"  griffinlim_dmel.wav     — our current path: dMel encode + Griffin-Lim", flush=True)
    print()
    print("Listen-test A/B:", flush=True)
    print("  - original vs hifigan_ceiling = vocoder quality (should be tiny)", flush=True)
    print("  - hifigan_ceiling vs griffinlim_dmel = vocoder choice (Griffin-Lim", flush=True)
    print("    is the bottleneck of our current path)", flush=True)


if __name__ == "__main__":
    main()
