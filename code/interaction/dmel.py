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
        self._mel_extractor = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            f_min=self.cfg.f_min,
            f_max=self.cfg.f_max,
            n_mels=self.cfg.n_mels,
            power=self.cfg.power,
            center=self.cfg.center,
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

    Useful as a smoke test: a clean tone should survive dMel encode → decode
    with audible (if not bit-exact) fidelity. Reports SNR and code statistics.
    """
    cfg = cfg or DMelConfig()
    t = torch.arange(int(cfg.sample_rate * duration_s), device=device).float() / cfg.sample_rate
    wave = 0.6 * torch.sin(2 * math.pi * freq_hz * t)
    dmel = DMel(cfg, device=device)
    codes = dmel.encode(wave)
    recon = dmel.decode(codes)
    # Pad/truncate to same length for comparison
    n = min(wave.shape[-1], recon.shape[-1])
    err = wave[:n] - recon[0, :n]
    signal_power = (wave[:n] ** 2).mean().item()
    noise_power = (err ** 2).mean().item() + 1e-12
    snr_db = 10.0 * math.log10(signal_power / noise_power)
    return {
        "snr_db": snr_db,
        "codes_shape": tuple(codes.shape),
        "codes_min": int(codes.min().item()),
        "codes_max": int(codes.max().item()),
        "codes_mean": float(codes.float().mean().item()),
        "n_unique_codes": int(codes.unique().numel()),
        "in_samples": int(wave.shape[-1]),
        "out_samples": int(recon.shape[-1]),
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
    print(f"[dmel] running 440Hz sine round-trip...", flush=True)
    metrics = round_trip_sine(cfg, freq_hz=440.0, duration_s=1.0, device=device)
    print(json.dumps(metrics, indent=2))
    if metrics["snr_db"] < 5.0:
        print(f"[dmel] WARNING: low SNR ({metrics['snr_db']:.1f} dB) — "
              f"reconstruction likely poor", flush=True)
    else:
        print(f"[dmel] OK: SNR={metrics['snr_db']:.1f} dB", flush=True)
