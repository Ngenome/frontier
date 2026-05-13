"""Paired-speaker LibriTTS dataloader for v5 fake-dialogue training.

Yields concatenated windows of the form:
  [speaker_A_audio_codes (W frames),
   TURN_BOUNDARY frame (1 frame),
   speaker_B_audio_codes (W frames)]

Total length = 2*W + 1 frames. The TURN_BOUNDARY is a special audio frame
with all codes set to a sentinel value (we use code 0 for all channels —
distinct from real low-energy frames because the regular surrounding
context disambiguates).

This is "fake dialogue" — A and B don't actually respond to each other —
but it exercises the dual-stream architecture: model must learn that
after the turn-boundary frame, the speaker characteristics change.

For sourcing pairs we use the streaming LibriTTS dataset and pair
consecutive examples from different speakers (the dataset has speaker_id
metadata).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import LibriTTSConfig


TURN_BOUNDARY_CODE = 0  # all-channel sentinel for the boundary frame


def pair_iterator(
    window_frames: int = 80,  # per-speaker window. Total = 2*80+1 = 161 frames
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    data_cfg: Optional[LibriTTSConfig] = None,
    audio_column: str = "audio",
    speaker_column: str = "speaker_id",
) -> Iterator[torch.Tensor]:
    """Yields paired-speaker windows [2*window_frames + 1, n_mels]."""
    dmel_cfg = dmel_cfg or DMelConfig()
    data_cfg = data_cfg or LibriTTSConfig()
    dmel = DMel(dmel_cfg, device=device)
    from datasets import load_dataset
    ds = load_dataset(data_cfg.repo_id, data_cfg.config_name,
                      split=data_cfg.split, streaming=True)
    resampler_cache = {}

    def get_resampler(orig_sr):
        if orig_sr not in resampler_cache:
            resampler_cache[orig_sr] = torchaudio.transforms.Resample(
                orig_sr, dmel_cfg.sample_rate
            ).to(device)
        return resampler_cache[orig_sr]

    # Buffer ungated examples until we have one from each of two distinct speakers
    pending: dict[str, list[torch.Tensor]] = {}

    for example in ds:
        audio = example[audio_column]
        spk = str(example.get(speaker_column, "unknown"))
        wav = torch.from_numpy(audio["array"]).float().to(device)
        if audio["sampling_rate"] != dmel_cfg.sample_rate:
            wav = get_resampler(audio["sampling_rate"])(wav)
        codes = dmel.encode(wav)[0]  # [T, n_mels]
        if codes.size(0) < window_frames:
            continue
        # Take one window from this clip (avoid double-using a single utterance
        # for both sides of the pair — would teach the model that "A's voice
        # continues" rather than "A talks then B talks")
        slice_codes = codes[:window_frames]
        pending.setdefault(spk, []).append(slice_codes)
        # When we have >= 2 distinct speakers in pending, emit a pair
        speakers = [s for s, c in pending.items() if c]
        if len(speakers) >= 2:
            a_spk = speakers[0]
            b_spk = speakers[1]
            a_codes = pending[a_spk].pop()
            b_codes = pending[b_spk].pop()
            if not pending[a_spk]:
                del pending[a_spk]
            if not pending[b_spk]:
                del pending[b_spk]
            # Build the boundary frame: all-zero codes, n_mels long
            boundary = torch.full(
                (1, a_codes.size(1)), TURN_BOUNDARY_CODE,
                dtype=a_codes.dtype, device=a_codes.device,
            )
            paired = torch.cat([a_codes, boundary, b_codes], dim=0)
            yield paired


if __name__ == "__main__":
    import sys
    import time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    dmel_cfg = DMelConfig.hifigan_compatible()
    it = pair_iterator(window_frames=80, device=device, dmel_cfg=dmel_cfg)
    t0 = time.time()
    for i, codes in enumerate(it):
        if i >= n:
            break
        print(f"[{i}] paired shape: {tuple(codes.shape)}  "
              f"boundary at frame 80: {codes[80].sum().item()} "
              f"(should be 0)  "
              f"A mean: {codes[:80].float().mean():.1f}  "
              f"B mean: {codes[81:].float().mean():.1f}",
              flush=True)
    print(f"[pairs] {n} pairs in {time.time()-t0:.1f}s", flush=True)
