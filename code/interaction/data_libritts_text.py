"""Streaming LibriTTS-R loader that yields paired (audio_codes, text_codes).

Same streaming pipeline as data_libritts.py, but each yielded window also
includes a text-token sequence approximately aligned to the audio frames
via uniform-spread interleaving (text_tokenizer.interleave_with_frames).

This is enough for inner-monologue training. Proper ASR-derived
alignments would be better but require a forced-alignment pass; we
defer that.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import LibriTTSConfig
import text_tokenizer as ttk


def text_audio_iterator(
    window_frames: int = 160,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    data_cfg: Optional[LibriTTSConfig] = None,
    audio_column: str = "audio",
    text_column: str = "text_normalized",
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yields (audio_codes [W, n_mels], text_codes [W]).

    text_codes is a list of W ints (text tokens, PAD where no character is
    sounded), spread uniformly across the audio window.
    """
    dmel_cfg = dmel_cfg or DMelConfig()
    data_cfg = data_cfg or LibriTTSConfig()
    dmel = DMel(dmel_cfg, device=device)
    from datasets import load_dataset
    try:
        ds = load_dataset(data_cfg.repo_id, data_cfg.config_name,
                          split=data_cfg.split, streaming=True)
    except Exception as e:
        print(f"[data] primary failed: {e}, fallback", flush=True)
        ds = load_dataset("blabble-io/libritts", data_cfg.config_name,
                          split=data_cfg.split, streaming=True)
    resampler_cache = {}

    def get_resampler(orig_sr):
        if orig_sr not in resampler_cache:
            resampler_cache[orig_sr] = torchaudio.transforms.Resample(
                orig_sr, dmel_cfg.sample_rate
            ).to(device)
        return resampler_cache[orig_sr]

    for example in ds:
        audio = example[audio_column]
        # Pick a text column that exists
        text = None
        for k in ("text_normalized", "text", "text_original", "normalized_text"):
            if k in example and example[k]:
                text = example[k]
                break
        if not text:
            continue
        wav = torch.from_numpy(audio["array"]).float().to(device)
        if audio["sampling_rate"] != dmel_cfg.sample_rate:
            wav = get_resampler(audio["sampling_rate"])(wav)
        codes = dmel.encode(wav)[0]  # [T, n_mels]
        n = codes.size(0)
        if n < window_frames:
            continue
        # Tokenize text once per utterance
        text_tokens = ttk.encode(text)
        # Slide non-overlapping windows. For each window we need to ALLOCATE
        # the right slice of text_tokens — approximated by proportional
        # position within the utterance.
        for start in range(0, n - window_frames + 1, window_frames):
            end = start + window_frames
            # Text slice proportional to the window's position in the audio
            t_start = (start * len(text_tokens)) // n
            t_end = (end * len(text_tokens)) // n
            window_text_tokens = text_tokens[t_start:t_end]
            text_codes = ttk.interleave_with_frames(window_text_tokens,
                                                     window_frames)
            text_codes_t = torch.tensor(text_codes, dtype=torch.long,
                                        device=device)
            yield codes[start:end], text_codes_t


if __name__ == "__main__":
    import sys, time
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dmel_cfg = DMelConfig.hifigan_compatible()
    it = text_audio_iterator(window_frames=160, device=device, dmel_cfg=dmel_cfg)
    t0 = time.time()
    for i, (audio_codes, text_codes) in enumerate(it):
        if i >= n:
            break
        non_pad_text = text_codes[text_codes != ttk.PAD]
        decoded = ttk.decode(non_pad_text.tolist())
        print(f"[{i}] audio: {tuple(audio_codes.shape)}  "
              f"text: {len(non_pad_text)} non-pad of {text_codes.numel()}  "
              f"= {decoded!r}", flush=True)
    print(f"[data] {n} pairs in {time.time()-t0:.1f}s", flush=True)
