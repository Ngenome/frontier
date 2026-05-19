"""Unified dialogue dataloader: user audio + assistant audio + assistant text.

Extends data_dialogue.py — also produces per-frame ASSISTANT text codes,
aligned EXACTLY using the per-utterance timing saved by gen_dialogue.py
(Kokoro gave us exact segment boundaries, so no Whisper needed).

Yields (user_codes, asst_codes, asst_text) windows:
  user_codes [W, n_mels]   - dMel codes of track_a (user)
  asst_codes [W, n_mels]   - dMel codes of track_b (assistant)
  asst_text  [W]           - char tokens for the assistant's speech,
                             PAD where the assistant isn't speaking
"""
from __future__ import annotations

import ast
import glob
import os
from typing import Iterator, Optional

import numpy as np
import torch
import torchaudio

from dmel import DMel, DMelConfig
import text_tokenizer as ttk


def _build_asst_text_codes(transcript, timing, n_frames, fps):
    """Per-frame assistant text codes. For each speaker-B utterance, spread
    its characters uniformly across the frames it occupies."""
    text_codes = [ttk.PAD] * n_frames
    lines = transcript.split("\n")
    for i, seg in enumerate(timing):
        if seg["speaker"] != "B":
            continue
        if i >= len(lines):
            break
        chars = ttk.encode(lines[i])
        if not chars:
            continue
        f_start = int(seg["start"] * fps)
        f_end = min(int(seg["end"] * fps), n_frames)
        span = max(1, f_end - f_start)
        for j, c in enumerate(chars):
            pos = f_start + (j * span) // len(chars)
            if 0 <= pos < n_frames:
                text_codes[pos] = c
    return text_codes


def dialogue_text_iterator(
    data_dir="data/synth_dialogue",
    window_frames: int = 200,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    shuffle: bool = True,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """data_dir: single path or list of paths (cycle 240: pool across dirs)."""
    dmel_cfg = dmel_cfg or DMelConfig.hifigan_compatible()
    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)
    fps = dmel_cfg.sample_rate / dmel_cfg.hop_length  # frames per second

    dirs = [data_dir] if isinstance(data_dir, str) else list(data_dir)
    files = []
    for d in dirs:
        files.extend(glob.glob(os.path.join(d, "dialogue_*.npz")))
    files.sort()
    if shuffle:
        np.random.default_rng(0).shuffle(files)

    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        # int16 (compressed) → rescale to [-1, 1] float32. float32 stays as-is.
        ta_raw = d["track_a"]
        tb_raw = d["track_b"]
        ta = ta_raw.astype(np.float32)
        tb = tb_raw.astype(np.float32)
        if ta_raw.dtype == np.int16:
            ta = ta / 32767.0
        if tb_raw.dtype == np.int16:
            tb = tb / 32767.0
        track_a = resampler(torch.from_numpy(ta).to(device))
        track_b = resampler(torch.from_numpy(tb).to(device))
        codes_a = dmel.encode(track_a)[0]
        codes_b, cont_b = dmel.encode_continuous(track_b)
        codes_b, cont_b = codes_b[0], cont_b[0]
        n = min(codes_a.size(0), codes_b.size(0))
        codes_a, codes_b, cont_b = codes_a[:n], codes_b[:n], cont_b[:n]
        if n < window_frames:
            continue
        # Build per-frame assistant text codes from exact timing
        try:
            timing = ast.literal_eval(str(d["timing"].item()))
            transcript = str(d["transcript"].item())
            text_codes = _build_asst_text_codes(transcript, timing, n, fps)
        except Exception:
            text_codes = [ttk.PAD] * n
        text_t = torch.tensor(text_codes, dtype=torch.long, device=device)
        for start in range(0, n - window_frames + 1, window_frames):
            end = start + window_frames
            yield (codes_a[start:end], codes_b[start:end],
                   cont_b[start:end], text_t[start:end])


if __name__ == "__main__":
    import sys
    import time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t0 = time.time()
    for i, (a, b, cont, txt) in enumerate(dialogue_text_iterator(window_frames=200, device=device)):
        if i >= n:
            break
        non_pad = (txt != ttk.PAD).sum().item()
        decoded = ttk.decode(txt[txt != ttk.PAD].tolist())
        print(f"[{i}] a={tuple(a.shape)} b={tuple(b.shape)} cont={tuple(cont.shape)} "
              f"txt={tuple(txt.shape)}  {non_pad} text frames = {decoded[:50]!r}", flush=True)
    print(f"[dlg-text] {n} windows in {time.time()-t0:.1f}s", flush=True)
