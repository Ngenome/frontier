"""Dual-stream dialogue dataloader.

Loads synthetic dialogue .npz files (track_a = speaker A, track_b =
speaker B, both 24kHz mono with silence where the other speaks),
dMel-encodes both, and yields aligned (dmel_a, dmel_b) windows.

For training the "assistant" model:
  - track_a is treated as the USER stream
  - track_b is treated as the ASSISTANT stream
  - the model sees both up to time t, predicts assistant frame t+1
"""
from __future__ import annotations

import glob
import os
from typing import Iterator, Optional

import numpy as np
import torch
import torchaudio

from dmel import DMel, DMelConfig


def dialogue_iterator(
    data_dir: "str | list[str]" = "data/synth_dialogue",
    window_frames: int = 200,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    shuffle: bool = True,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yields (dmel_a [window_frames, n_mels], dmel_b [window_frames, n_mels]).

    Synthetic dialogue is 24kHz; dMel wants 16kHz, so we resample.

    `data_dir` may be a single path or a list of paths. When a list is
    passed, dialogue_*.npz files are pooled across dirs (filenames collide
    across dirs — DailyDialog and LLM both use sequential numbering — but
    the full path keys are distinct, so pooling is safe).
    """
    dmel_cfg = dmel_cfg or DMelConfig.hifigan_compatible()
    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)

    dirs = [data_dir] if isinstance(data_dir, str) else list(data_dir)
    files = []
    for d in dirs:
        files.extend(glob.glob(os.path.join(d, "dialogue_*.npz")))
    files.sort()
    if shuffle:
        rng = np.random.default_rng(0)
        rng.shuffle(files)

    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        # Audio may be stored as float32 [-1,1] (original) or int16
        # [-32768,32767] (compressed in cycle 238 to save disk). Detect
        # and rescale int16 back to [-1,1].
        ta_raw = d["track_a"]
        tb_raw = d["track_b"]
        ta = ta_raw.astype(np.float32)
        tb = tb_raw.astype(np.float32)
        if ta_raw.dtype == np.int16:
            ta = ta / 32767.0
        if tb_raw.dtype == np.int16:
            tb = tb / 32767.0
        track_a = torch.from_numpy(ta).to(device)
        track_b = torch.from_numpy(tb).to(device)
        # Resample 24k -> 16k
        track_a = resampler(track_a)
        track_b = resampler(track_b)
        # dMel encode
        codes_a = dmel.encode(track_a)[0]  # [T, n_mels]
        codes_b = dmel.encode(track_b)[0]
        n = min(codes_a.size(0), codes_b.size(0))
        codes_a = codes_a[:n]
        codes_b = codes_b[:n]
        if n < window_frames:
            continue
        # Non-overlapping windows
        for start in range(0, n - window_frames + 1, window_frames):
            end = start + window_frames
            yield codes_a[start:end], codes_b[start:end]


if __name__ == "__main__":
    import sys
    import time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t0 = time.time()
    it = dialogue_iterator(window_frames=200, device=device)
    for i, (a, b) in enumerate(it):
        if i >= n:
            break
        # How much of each window is "active" (non-silence-ish)?
        a_active = (a.float().mean(-1) > 25).float().mean().item()
        b_active = (b.float().mean(-1) > 25).float().mean().item()
        print(f"[{i}] a={tuple(a.shape)} b={tuple(b.shape)}  "
              f"A active {a_active*100:.0f}%  B active {b_active*100:.0f}%",
              flush=True)
    print(f"[dialogue] {n} windows in {time.time()-t0:.1f}s", flush=True)
