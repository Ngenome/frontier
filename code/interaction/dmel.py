"""dMel — discretized log-mel-spectrogram audio tokenizer.

Based on Bai et al. 2024, arXiv:2407.15835. The key idea is to skip the audio
codec entirely: just compute a log-mel-spectrogram, quantize each (frame,
mel-bin) value to an ordinal bin, and treat the resulting integer grid as
tokens. To decode, dequantize back to log-mel and run a standard mel
vocoder. Streaming-friendly (no encoder dependency between frames).

This module targets torch + torchaudio; it does NOT pull in librosa or
heavyweight audio libraries. Vocoder choice is deliberately separable —
see vocoder.py.

Standard config (matches the dMel paper):
    sample_rate = 16000
    n_fft       = 1024
    win_length  = 400  (25ms)
    hop_length  = 160  (10ms hop = 100 fps)
    n_mels      = 80
    f_min, f_max = 0, 8000
    n_bins      = 80  (per-channel ordinal bins)
    db_range    = (-100 dB, 20 dB)

At 200ms = 20 frames. Each frame contributes 80 mel codes, predicted in
parallel by a depth head (not by the main transformer). Total tokens added
to the main sequence per 200ms of audio: 20.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchaudio


@dataclass(frozen=True)
class DMelConfig:
    sample_rate: int = 16000
    n_fft: int = 1024
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    n_bins: int = 80
    db_min: float = -100.0
    db_max: float = 20.0
    power: float = 2.0
    center: bool = True
    mel_scale: str = "htk"   # "htk" (default dMel) or "slaney" (HiFi-GAN)
    norm: str = "none"        # "none" or "slaney"

    @classmethod
    def hifigan_compatible(cls) -> "DMelConfig":
        """Config that matches SpeechBrain HiFi-GAN's expected mel spec.
        Use this when training a dMel-LM whose outputs will be vocoded by
        speechbrain/tts-hifigan-libritts-16kHz. The dB-scale quantization
        still applies; only the mel-spec frontend changes.
        """
        return cls(
            sample_rate=16000,
            n_fft=1024,
            win_length=1024,
            hop_length=256,
            n_mels=80,
            f_min=0.0,
            f_max=8000.0,
            power=1.0,           # amplitude (HiFi-GAN), not power
            mel_scale="slaney",
            norm="slaney",
        )

    @property
    def frames_per_second(self) -> int:
        return self.sample_rate // self.hop_length

    @property
    def samples_per_microturn(self) -> int:
        return self.sample_rate // 5  # 200ms

    @property
    def frames_per_microturn(self) -> int:
        return self.samples_per_microturn // self.hop_length


class DMel:
    """Encode/decode dMel codes. Lazy mel-spectrogram + inverse on demand."""

    def __init__(self, cfg: DMelConfig | None = None, device: str | torch.device = "cpu"):
        self.cfg = cfg or DMelConfig()
        self.device = torch.device(device)
        mel_kwargs = dict(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            f_min=self.cfg.f_min,
            f_max=self.cfg.f_max,
            n_mels=self.cfg.n_mels,
            power=self.cfg.power,
            center=self.cfg.center,
            mel_scale=self.cfg.mel_scale,
        )
        if self.cfg.norm != "none":
            mel_kwargs["norm"] = self.cfg.norm
        self._mel_extractor = torchaudio.transforms.MelSpectrogram(
            **mel_kwargs
        ).to(self.device)
        self._inv_mel = torchaudio.transforms.InverseMelScale(
            n_stft=self.cfg.n_fft // 2 + 1,
            n_mels=self.cfg.n_mels,
            sample_rate=self.cfg.sample_rate,
            f_min=self.cfg.f_min,
            f_max=self.cfg.f_max,
        ).to(self.device)

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """PCM waveform → dMel codes.

        waveform: [batch, time] or [time], float in [-1, 1], sample_rate = cfg.sample_rate.
        Returns codes: [batch, frames, n_mels] int64 in [0, n_bins).
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        mel = self._mel_extractor(waveform)  # [B, n_mels, frames]
        # log power → dB-ish scale
        log_mel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        # Normalize each (B, n_mels, frame) value into [0, 1] using fixed db range,
        # then quantize to n_bins ordinal levels. Per-channel range is the same so
        # bins remain comparable across mel channels.
        normed = (log_mel - self.cfg.db_min) / (self.cfg.db_max - self.cfg.db_min)
        normed = normed.clamp(0.0, 1.0)
        codes = (normed * (self.cfg.n_bins - 1)).round().long()
        # Transpose to [B, frames, n_mels] for downstream consumption.
        return codes.transpose(1, 2).contiguous()

    def encode_continuous(self, waveform: torch.Tensor):
        """Like encode() but also returns the CONTINUOUS normalized log-mel
        (pre-quantization), in [0, 1]. Used as the target for flow-matching
        output heads (TML-style continuous audio output).

        Returns (codes [B, frames, n_mels] int64, cont [B, frames, n_mels] float).
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        mel = self._mel_extractor(waveform)
        log_mel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        normed = (log_mel - self.cfg.db_min) / (self.cfg.db_max - self.cfg.db_min)
        normed = normed.clamp(0.0, 1.0)
        codes = (normed * (self.cfg.n_bins - 1)).round().long()
        codes = codes.transpose(1, 2).contiguous()
        cont = normed.transpose(1, 2).contiguous()  # [B, frames, n_mels] in [0,1]
        return codes, cont

    def decode(self, codes: torch.Tensor, n_iter: int = 32) -> torch.Tensor:
        """dMel codes → reconstructed waveform via Griffin-Lim.

        codes: [batch, frames, n_mels] int64 in [0, n_bins).
        Returns: [batch, time] float in roughly [-1, 1] (no clipping enforced).

        n_iter is Griffin-Lim iterations. 32 is the cheap "good enough" point;
        learned vocoders (HiFi-GAN) will replace this for the final system.
        """
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        codes = codes.to(self.device)
        # Dequantize to log-mel
        normed = codes.float() / (self.cfg.n_bins - 1)
        log_mel = normed * (self.cfg.db_max - self.cfg.db_min) + self.cfg.db_min
        # → power-mel
        mel = torch.pow(10.0, log_mel / 10.0)
        # → linear power spectrogram (inverse mel filterbank)
        mel = mel.transpose(1, 2).contiguous()  # [B, n_mels, frames]
        lin = self._inv_mel(mel)  # [B, n_freq, frames]
        # Griffin-Lim wants magnitude, not power → sqrt
        mag = torch.sqrt(lin.clamp_min(0.0))
        gl = torchaudio.transforms.GriffinLim(
            n_fft=self.cfg.n_fft,
            n_iter=n_iter,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            power=1.0,
        ).to(self.device)
        waveform = gl(mag)
        return waveform


def round_trip_sine(cfg: DMelConfig | None = None, freq_hz: float = 440.0,
                    duration_s: float = 1.0, device: str = "cpu") -> dict:
    """Synthetic sine round-trip. Returns a dict with metrics.

    Reports two distinct fidelities:
      - "encoder_lsd_db": log-spectral distance between input and dequantized
        log-mel-spectrogram. This measures dMel's quantization loss only,
        independent of vocoder.
      - "vocoder_snr_db": waveform-domain SNR after Griffin-Lim. Will be
        poor for pure tones (phase reconstruction), but should be reasonable
        for speech-like inputs. Replaced by HiFi-GAN later.
    """
    cfg = cfg or DMelConfig()
    t = torch.arange(int(cfg.sample_rate * duration_s), device=device).float() / cfg.sample_rate
    wave = 0.6 * torch.sin(2 * math.pi * freq_hz * t)
    dmel = DMel(cfg, device=device)
    codes = dmel.encode(wave)

    # Encoder-only fidelity: compute original log-mel, then quantized→dequantized log-mel.
    mel_orig = dmel._mel_extractor(wave.unsqueeze(0))
    log_mel_orig = (10.0 * torch.log10(mel_orig.clamp_min(1e-10))).clamp(
        cfg.db_min, cfg.db_max
    )
    normed = codes.float() / (cfg.n_bins - 1)
    log_mel_recon = (normed * (cfg.db_max - cfg.db_min) + cfg.db_min).transpose(1, 2)
    encoder_lsd_db = (log_mel_orig - log_mel_recon).pow(2).mean().sqrt().item()

    # Vocoder pipeline (Griffin-Lim)
    recon_wave = dmel.decode(codes)
    n = min(wave.shape[-1], recon_wave.shape[-1])
    err = wave[:n] - recon_wave[0, :n]
    signal_power = (wave[:n] ** 2).mean().item()
    noise_power = (err ** 2).mean().item() + 1e-12
    vocoder_snr_db = 10.0 * math.log10(signal_power / noise_power)

    return {
        "encoder_lsd_db": encoder_lsd_db,  # lower is better; <2 dB is good
        "vocoder_snr_db": vocoder_snr_db,  # higher is better
        "codes_shape": tuple(codes.shape),
        "codes_min": int(codes.min().item()),
        "codes_max": int(codes.max().item()),
        "codes_mean": float(codes.float().mean().item()),
        "n_unique_codes": int(codes.unique().numel()),
        "in_samples": int(wave.shape[-1]),
        "out_samples": int(recon_wave.shape[-1]),
    }


def round_trip_chirp(cfg: DMelConfig | None = None, f0: float = 100.0, f1: float = 4000.0,
                     duration_s: float = 1.0, device: str = "cpu") -> dict:
    """Log-frequency chirp round-trip. Broadband signal — Griffin-Lim does better
    on this than on a pure tone. Same metrics as round_trip_sine."""
    cfg = cfg or DMelConfig()
    n = int(cfg.sample_rate * duration_s)
    t = torch.arange(n, device=device).float() / cfg.sample_rate
    # log-frequency chirp: f(t) = f0 * (f1/f0) ** (t/duration)
    k = (f1 / f0) ** (1.0 / duration_s)
    phase = 2 * math.pi * f0 * (k ** t - 1) / math.log(k)
    wave = 0.6 * torch.sin(phase)
    dmel = DMel(cfg, device=device)
    codes = dmel.encode(wave)
    mel_orig = dmel._mel_extractor(wave.unsqueeze(0))
    log_mel_orig = (10.0 * torch.log10(mel_orig.clamp_min(1e-10))).clamp(
        cfg.db_min, cfg.db_max
    )
    normed = codes.float() / (cfg.n_bins - 1)
    log_mel_recon = (normed * (cfg.db_max - cfg.db_min) + cfg.db_min).transpose(1, 2)
    encoder_lsd_db = (log_mel_orig - log_mel_recon).pow(2).mean().sqrt().item()
    recon_wave = dmel.decode(codes)
    nmin = min(wave.shape[-1], recon_wave.shape[-1])
    err = wave[:nmin] - recon_wave[0, :nmin]
    signal_power = (wave[:nmin] ** 2).mean().item()
    noise_power = (err ** 2).mean().item() + 1e-12
    vocoder_snr_db = 10.0 * math.log10(signal_power / noise_power)
    return {
        "encoder_lsd_db": encoder_lsd_db,
        "vocoder_snr_db": vocoder_snr_db,
        "codes_shape": tuple(codes.shape),
        "n_unique_codes": int(codes.unique().numel()),
    }


if __name__ == "__main__":
    import json
    import sys

    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    print(f"[dmel] device={device}", flush=True)
    cfg = DMelConfig()
    print(f"[dmel] cfg: fps={cfg.frames_per_second} "
          f"samples/microturn={cfg.samples_per_microturn} "
          f"frames/microturn={cfg.frames_per_microturn}", flush=True)
    print(f"[dmel] sine 440Hz round-trip...", flush=True)
    sine_metrics = round_trip_sine(cfg, freq_hz=440.0, duration_s=1.0, device=device)
    print(json.dumps(sine_metrics, indent=2))

    print(f"[dmel] chirp 100-4000Hz round-trip...", flush=True)
    chirp_metrics = round_trip_chirp(cfg, f0=100, f1=4000, duration_s=1.0, device=device)
    print(json.dumps(chirp_metrics, indent=2))

    # The interesting metric is encoder_lsd_db — that's dMel's information loss,
    # independent of vocoder quality. Anything <3 dB is good per the paper.
    enc_lsd = max(sine_metrics["encoder_lsd_db"], chirp_metrics["encoder_lsd_db"])
    print(f"\n[dmel] worst encoder LSD: {enc_lsd:.2f} dB", flush=True)
    if enc_lsd < 3.0:
        print(f"[dmel] OK: encoder fidelity within paper's target (<3 dB LSD)", flush=True)
    else:
        print(f"[dmel] WARNING: encoder LSD high — quantization may be too coarse",
              flush=True)
