"""Streaming LibriTTS-R loader with Whisper-aligned per-frame text codes.

Each yielded window contains (audio_codes [W, n_mels], text_codes [W]) where
text_codes[f] is the character being spoken at frame f (or PAD), as determined
by Whisper word-timestamp inference.

This is the proper version of inner monologue alignment, replacing the
uniform-spread heuristic from data_libritts_text.py that caused v4 to fail.

Performance: Whisper-small inference is ~1-2s per utterance after warmup.
For 1024 windows (~340 utterances at ~3 windows/utt) → ~10-15 min preprocessing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import LibriTTSConfig
from align_text import align_text_to_frames


def aligned_text_audio_iterator(
    window_frames: int = 160,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    data_cfg: Optional[LibriTTSConfig] = None,
    audio_column: str = "audio",
    progress_every: int = 32,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Same as data_libritts_text.text_audio_iterator but with Whisper
    alignment instead of uniform spread."""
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

    n_emitted = 0
    n_utterances = 0
    for example in ds:
        audio = example[audio_column]
        text = None
        for k in ("text_normalized", "text", "text_original", "normalized_text"):
            if k in example and example[k]:
                text = example[k]
                break
        if not text:
            continue
        n_utterances += 1
        wav = torch.from_numpy(audio["array"]).float().to(device)
        if audio["sampling_rate"] != dmel_cfg.sample_rate:
            wav = get_resampler(audio["sampling_rate"])(wav)
        codes = dmel.encode(wav)[0]  # [T, n_mels]
        n = codes.size(0)
        if n < window_frames:
            continue

        # Align the FULL utterance once (cheaper than per-window)
        full_text_codes = align_text_to_frames(
            wav, text,
            sample_rate=dmel_cfg.sample_rate,
            hop_length=dmel_cfg.hop_length,
            n_frames=n, device=device,
        )

        for start in range(0, n - window_frames + 1, window_frames):
            end = start + window_frames
            yield codes[start:end], full_text_codes[start:end].to(device)
            n_emitted += 1
            if n_emitted % progress_every == 0:
                print(f"[aligned] emitted {n_emitted} windows "
                      f"from {n_utterances} utterances", flush=True)


if __name__ == "__main__":
    import sys
    import time
    import text_tokenizer as ttk
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dmel_cfg = DMelConfig.hifigan_compatible()
    it = aligned_text_audio_iterator(window_frames=160, device=device,
                                      dmel_cfg=dmel_cfg, progress_every=4)
    t0 = time.time()
    for i, (audio_codes, text_codes) in enumerate(it):
        if i >= n:
            break
        non_pad = (text_codes != ttk.PAD).sum().item()
        decoded = ttk.decode(text_codes.tolist())
        print(f"[{i}] non-pad {non_pad}/160 "
              f"= {decoded!r}", flush=True)
    print(f"[aligned] {n} windows in {time.time()-t0:.1f}s "
          f"= {(time.time()-t0)/n:.2f}s/window", flush=True)
