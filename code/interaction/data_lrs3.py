"""LRS3 multimodal dataloader: yields paired (audio_codes, video_frames).

LRS3 format:
  audio: list of int (16kHz)
  video: list of frames, each frame is [96, 96] grayscale list-of-lists

We dMel-encode audio and pass video frames through as raw arrays.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np
import torch
import torchaudio

from dmel import DMel, DMelConfig


def lrs3_iterator(
    n_audio_frames: int = 160,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    split: str = "train",
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yields (audio_codes [n_audio_frames, n_mels], video_frames [T_video, 96, 96]).

    For LRS3 at audio 16kHz and video 25fps:
      n_audio_frames (e.g. 160) covers 160 * hop/16000 = 160*256/16000 = 2.56s
      => T_video = 2.56 * 25 = 64 frames
    """
    from datasets import load_dataset
    dmel_cfg = dmel_cfg or DMelConfig.hifigan_compatible()
    dmel = DMel(dmel_cfg, device=device)

    ds = load_dataset("mattymchen/lrs3-test", split=split, streaming=True)
    samples_per_window = n_audio_frames * dmel_cfg.hop_length  # 160*256 = 40960
    audio_seconds = samples_per_window / dmel_cfg.sample_rate   # 2.56
    expected_video = int(audio_seconds * 25)                    # 64

    for ex in ds:
        audio_arr = np.asarray(ex["audio"], dtype=np.float32) / 32768.0
        video_arr = np.asarray(ex["video"], dtype=np.uint8)  # [T_v, 96, 96]
        if audio_arr.shape[0] < samples_per_window:
            continue
        if video_arr.shape[0] < expected_video:
            continue
        wav = torch.from_numpy(audio_arr[:samples_per_window]).to(device)
        codes = dmel.encode(wav)[0]  # [n_audio_frames(+/-1), n_mels]
        codes = codes[:n_audio_frames]
        if codes.size(0) < n_audio_frames:
            continue
        video = torch.from_numpy(video_arr[:expected_video]).to(device)
        yield codes, video


if __name__ == "__main__":
    import sys
    import time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t0 = time.time()
    for i, (a, v) in enumerate(lrs3_iterator(n_audio_frames=160, device=device)):
        if i >= n:
            break
        print(f"[{i}] audio={tuple(a.shape)} video={tuple(v.shape)} "
              f"audio_range=[{a.min().item()},{a.max().item()}] "
              f"video_range=[{v.min().item()},{v.max().item()}]", flush=True)
    print(f"[lrs3] {n} pairs in {time.time()-t0:.1f}s", flush=True)
