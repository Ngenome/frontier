"""Streaming LibriTTS-R loader + on-the-fly dMel tokenization.

We don't pre-download or cache: each training step pulls a fresh utterance
from HF datasets in streaming mode, runs it through dMel, and yields chunks
of the desired training-window length.

Usage:
    from data_libritts import dmel_iterator
    for codes in dmel_iterator(window_frames=256, sample_rate=16000):
        # codes: [256, 80] int64 — dMel codes for one 2.56s window
        ...
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torchaudio

from dmel import DMel, DMelConfig


@dataclass
class LibriTTSConfig:
    # We use libritts_r (cleaned-up LibriTTS). "clean" subsets only.
    repo_id: str = "mythicinfinity/libritts_r"  # alternative open mirror
    config_name: str = "clean"  # 100 + 360 hour clean subsets
    split: str = "train.clean.100"
    audio_column: str = "audio"
    # dMel expects 16kHz. LibriTTS-R is 24kHz; we resample.
    target_sample_rate: int = 16000
    streaming: bool = True


def _load_stream(cfg: LibriTTSConfig):
    """Load HF streaming dataset. Tries the primary repo, falls back to the
    standard LibriTTS if libritts_r is unavailable."""
    from datasets import load_dataset
    try:
        ds = load_dataset(
            cfg.repo_id,
            cfg.config_name,
            split=cfg.split,
            streaming=cfg.streaming,
        )
        return ds, cfg.repo_id
    except Exception as e:
        print(f"[data] primary {cfg.repo_id} failed: {e}; falling back", flush=True)
        # Fallback: classic LibriTTS
        ds = load_dataset(
            "blabble-io/libritts",
            cfg.config_name,
            split=cfg.split,
            streaming=cfg.streaming,
        )
        return ds, "blabble-io/libritts"


def dmel_iterator(
    window_frames: int = 256,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    data_cfg: Optional[LibriTTSConfig] = None,
    seed: int = 0,
    pad_short: bool = True,
) -> Iterator[torch.Tensor]:
    """Yields dMel-code windows of shape [window_frames, n_mels].

    Each utterance is dMel-encoded once; we then slice it into non-overlapping
    windows. Short utterances are zero-padded (if pad_short=True) and a single
    short window is yielded. Long ones produce multiple windows.
    """
    dmel_cfg = dmel_cfg or DMelConfig()
    data_cfg = data_cfg or LibriTTSConfig()
    dmel = DMel(dmel_cfg, device=device)
    ds, repo = _load_stream(data_cfg)
    print(f"[data] streaming from {repo} split={data_cfg.split}", flush=True)

    resampler_cache = {}

    def get_resampler(orig_sr):
        if orig_sr not in resampler_cache:
            resampler_cache[orig_sr] = torchaudio.transforms.Resample(
                orig_sr, dmel_cfg.sample_rate
            ).to(device)
        return resampler_cache[orig_sr]

    for example in ds:
        audio = example[data_cfg.audio_column]
        # audio is a dict {"array": np.ndarray, "sampling_rate": int}
        arr = audio["array"]
        orig_sr = audio["sampling_rate"]
        wav = torch.from_numpy(arr).float().to(device)
        if orig_sr != dmel_cfg.sample_rate:
            wav = get_resampler(orig_sr)(wav)
        # Encode the whole utterance once
        codes = dmel.encode(wav)[0]  # [n_frames, n_mels]
        n_frames = codes.size(0)
        if n_frames < window_frames:
            if pad_short:
                pad_n = window_frames - n_frames
                # pad with code 0 (lowest energy)
                pad = torch.zeros(pad_n, codes.size(1),
                                  dtype=codes.dtype, device=codes.device)
                codes = torch.cat([codes, pad], dim=0)
                yield codes
            continue
        # Non-overlapping windows
        for start in range(0, n_frames - window_frames + 1, window_frames):
            yield codes[start:start + window_frames]


def collect_batch(
    n_samples: int = 32,
    window_frames: int = 256,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    data_cfg: Optional[LibriTTSConfig] = None,
) -> torch.Tensor:
    """Collect a single batch of dMel windows. Useful for quick tests."""
    it = dmel_iterator(window_frames=window_frames, device=device,
                       dmel_cfg=dmel_cfg, data_cfg=data_cfg)
    samples = []
    for i, codes in enumerate(it):
        samples.append(codes)
        if len(samples) >= n_samples:
            break
    return torch.stack(samples, dim=0)  # [B, T, n_mels]


if __name__ == "__main__":
    import sys
    import time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    print(f"[data] smoke test: collecting {n} dMel windows", flush=True)
    t0 = time.time()
    batch = collect_batch(n_samples=n, window_frames=256, device=device)
    dt = time.time() - t0
    print(f"[data] batch shape: {tuple(batch.shape)} dtype={batch.dtype}", flush=True)
    print(f"[data] codes min={int(batch.min())} max={int(batch.max())} "
          f"mean={float(batch.float().mean()):.1f}", flush=True)
    print(f"[data] unique codes used: {int(batch.unique().numel())}", flush=True)
    print(f"[data] collection time: {dt:.1f}s "
          f"({dt/n:.2f}s per window)", flush=True)
