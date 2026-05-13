"""Run v2's model-generated dMel codes through HiFi-GAN (with frame
interpolation to bridge our hop=160 to HiFi-GAN's expected hop=256).

This is the most direct test of "does the model output sound like anything
through a real vocoder?". If the audio still sounds like noise after
HiFi-GAN, the model is the bottleneck. If it sounds noticeably better
than the Griffin-Lim version, the vocoder gap was real.

The interpolation introduces some error (we're warping the time axis by
160/256 = 0.625x in mel-frame space, then HiFi-GAN un-warps it via its
own hop). For a quick A/B this is acceptable; the proper fix is a v3
retrain with matching hop config.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import dmel_iterator, LibriTTSConfig
from test_dmel_lm import load_model, generate_continuation
from hifigan_ceiling import load_hifigan, HiFiGanMelConfig


def dmel_codes_to_hifigan_log_mel(
    codes: torch.Tensor,  # [T, n_channels] int
    dmel_cfg: DMelConfig,
    hifigan_cfg: HiFiGanMelConfig,
) -> torch.Tensor:
    """dMel codes → log-mel that HiFi-GAN expects.
    Steps:
      1. Dequantize codes to dB-scale log-mel (matches dmel.decode internals)
      2. Convert from dB to natural-log (HiFi-GAN expects ln(mel))
      3. Time-interpolate from hop=160 grid to hop=256 grid
      4. Return [1, n_mels, n_frames_new]
    """
    # 1. Dequantize
    normed = codes.float() / (dmel_cfg.n_bins - 1)
    log_mel_db = normed * (dmel_cfg.db_max - dmel_cfg.db_min) + dmel_cfg.db_min
    # log_mel_db: [T, n_mels] in dB

    # 2. Convert dB → ln (natural log).
    # HiFi-GAN's expected input is ln(mel_amplitude). dMel's quantized scale is
    # 10*log10(mel_power). To go from dB (10*log10) to ln of amplitude:
    #   power = 10^(db/10)
    #   amplitude = sqrt(power)
    #   ln(amplitude) = 0.5 * ln(power) = 0.5 * (db/10) * ln(10) = db * ln(10)/20
    log_mel_ln = log_mel_db * (torch.log(torch.tensor(10.0)) / 20.0)
    log_mel_ln = log_mel_ln.transpose(0, 1).unsqueeze(0)  # [1, n_mels, T]

    # 3. Time-interpolate frames hop=160 → hop=256
    # Duration of T frames at hop=160 = T * 160 samples
    # At hop=256, that's (T * 160 / 256) = T * 0.625 frames
    n_in = log_mel_ln.size(-1)
    n_out = max(1, int(round(n_in * dmel_cfg.hop_length / hifigan_cfg.hop_length)))
    log_mel_resampled = F.interpolate(
        log_mel_ln, size=n_out, mode="linear", align_corners=True
    )
    return log_mel_resampled  # [1, n_mels, n_out]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v2/ckpt.pt"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "checkpoints/dmel_lm_v2/hifigan_model"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[hg-model] device={device} ckpt={ckpt}", flush=True)

    # Load model + dMel + HiFi-GAN
    model, train_cfg, _ = load_model(ckpt, device)
    dmel_cfg = DMelConfig()
    dmel = DMel(dmel_cfg, device=device)
    vocoder = load_hifigan(device)
    hifigan_cfg = HiFiGanMelConfig()

    # Pull a seed clip from LibriTTS test
    print(f"[hg-model] fetching seed clip...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = dmel_iterator(window_frames=train_cfg.window, device=device,
                       data_cfg=data_cfg)
    seed_codes = next(it)  # [T, C]
    n_seed = 64
    seed = seed_codes[:n_seed]
    print(f"[hg-model] seed: {n_seed} frames ({n_seed * 0.01:.2f}s)",
          flush=True)

    # Generate continuation (sampled, T=0.8 for variety)
    print(f"[hg-model] generating 200 continuation frames (2.00s)...",
          flush=True)
    full_codes = generate_continuation(
        model, train_cfg, seed,
        n_new_frames=200, temperature=0.8, greedy=False,
        device=device,
    )
    print(f"[hg-model] output codes: {tuple(full_codes.shape)}", flush=True)

    # === Path A: model codes → HiFi-GAN ===
    print(f"[hg-model] decoding via HiFi-GAN (with hop interpolation)...",
          flush=True)
    log_mel = dmel_codes_to_hifigan_log_mel(full_codes, dmel_cfg, hifigan_cfg)
    print(f"[hg-model] resampled mel shape: {tuple(log_mel.shape)} "
          f"(from {full_codes.size(0)} hop-160 frames → "
          f"{log_mel.size(-1)} hop-256 frames)", flush=True)
    with torch.no_grad():
        wav_hifi = vocoder.decode_batch(log_mel.squeeze(0))
    if wav_hifi.dim() == 3:
        wav_hifi = wav_hifi.squeeze(1)
    torchaudio.save(os.path.join(out_dir, "model_hifigan.wav"),
                    wav_hifi.cpu().float(), hifigan_cfg.sample_rate)

    # === Path B: model codes → Griffin-Lim (existing) ===
    print(f"[hg-model] decoding via Griffin-Lim for comparison...", flush=True)
    wav_gl = dmel.decode(full_codes.unsqueeze(0))
    torchaudio.save(os.path.join(out_dir, "model_griffinlim.wav"),
                    wav_gl.cpu().float(), dmel_cfg.sample_rate)

    # === Path C: just the seed via HiFi-GAN (no generation, control) ===
    print(f"[hg-model] decoding seed only via HiFi-GAN (control)...", flush=True)
    seed_log_mel = dmel_codes_to_hifigan_log_mel(seed, dmel_cfg, hifigan_cfg)
    with torch.no_grad():
        wav_seed_hifi = vocoder.decode_batch(seed_log_mel.squeeze(0))
    if wav_seed_hifi.dim() == 3:
        wav_seed_hifi = wav_seed_hifi.squeeze(1)
    torchaudio.save(os.path.join(out_dir, "seed_hifigan.wav"),
                    wav_seed_hifi.cpu().float(), hifigan_cfg.sample_rate)

    print(f"\n[hg-model] DONE. Three wavs in {out_dir}:", flush=True)
    print(f"  seed_hifigan.wav       = real LibriTTS seed via HiFi-GAN", flush=True)
    print(f"                            (this is the input the model 'heard')", flush=True)
    print(f"  model_hifigan.wav      = seed + model-generated 2s via HiFi-GAN", flush=True)
    print(f"  model_griffinlim.wav   = same content via Griffin-Lim", flush=True)
    print()
    print("A/B test:", flush=True)
    print("  seed_hifigan vs model_hifigan = the model's prediction quality", flush=True)
    print("    (same vocoder, the change is the model's output codes)", flush=True)
    print("  model_hifigan vs model_griffinlim = vocoder choice on model output", flush=True)


if __name__ == "__main__":
    main()
