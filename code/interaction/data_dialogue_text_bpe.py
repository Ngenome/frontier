"""Unified dialogue dataloader for v20 — Qwen BPE text instead of 40-char.

Identical in structure to data_dialogue_text.py, but the assistant text
stream uses Qwen's OWN BPE tokenizer and vocabulary instead of the
40-char tokenizer. This is the change that lets the text stream connect
to Qwen's language knowledge (see BACKBONE_PLAN.md) — a char-level vocab
could never carry semantics.

Yields (user_codes, asst_codes, asst_cont, asst_text) windows:
  user_codes [W, n_mels]   - dMel codes of track_a (user)
  asst_codes [W, n_mels]   - dMel codes of track_b (assistant)
  asst_cont  [W, n_mels]   - continuous mel of track_b (flow target)
  asst_text  [W]           - Qwen BPE token ids for the assistant's speech,
                             PAD_ID where the assistant isn't speaking

BPE tokens are coarser than chars (a 10-word utterance is ~12-15 tokens,
not ~50 chars), so they're spread more sparsely over the frame grid —
same placement scheme as the char version, just fewer non-PAD frames.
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

QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Lazy tokenizer singleton — loaded once on first use.
_TOKENIZER = None
_PAD_ID = None


def get_tokenizer():
    """Qwen BPE tokenizer + the pad id used for 'assistant not speaking'
    frames. Cached. PAD_ID doubles as cross-entropy ignore_index in v20."""
    global _TOKENIZER, _PAD_ID
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(QWEN_ID)
        _PAD_ID = (_TOKENIZER.pad_token_id
                   if _TOKENIZER.pad_token_id is not None
                   else _TOKENIZER.eos_token_id)
    return _TOKENIZER, _PAD_ID


def _build_asst_text_codes(transcript, timing, n_frames, fps):
    """Per-frame assistant BPE token ids. For each speaker-B utterance,
    spread its BPE tokens uniformly across the frames it occupies; PAD
    everywhere else."""
    tok, pad_id = get_tokenizer()
    text_codes = [pad_id] * n_frames
    lines = transcript.split("\n")
    for i, seg in enumerate(timing):
        if seg["speaker"] != "B":
            continue
        if i >= len(lines):
            break
        ids = tok.encode(lines[i], add_special_tokens=False)
        if not ids:
            continue
        f_start = int(seg["start"] * fps)
        f_end = min(int(seg["end"] * fps), n_frames)
        span = max(1, f_end - f_start)
        for j, tid in enumerate(ids):
            pos = f_start + (j * span) // len(ids)
            if 0 <= pos < n_frames:
                text_codes[pos] = tid
    return text_codes


def dialogue_text_bpe_iterator(
    data_dir: str = "data/synth_dialogue",
    window_frames: int = 200,
    device: str = "cuda",
    dmel_cfg: Optional[DMelConfig] = None,
    shuffle: bool = True,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    dmel_cfg = dmel_cfg or DMelConfig.hifigan_compatible()
    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)
    fps = dmel_cfg.sample_rate / dmel_cfg.hop_length

    files = sorted(glob.glob(os.path.join(data_dir, "dialogue_*.npz")))
    if shuffle:
        np.random.default_rng(0).shuffle(files)

    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        track_a = resampler(torch.from_numpy(d["track_a"].astype(np.float32)).to(device))
        track_b = resampler(torch.from_numpy(d["track_b"].astype(np.float32)).to(device))
        codes_a = dmel.encode(track_a)[0]
        codes_b, cont_b = dmel.encode_continuous(track_b)
        codes_b, cont_b = codes_b[0], cont_b[0]
        n = min(codes_a.size(0), codes_b.size(0))
        codes_a, codes_b, cont_b = codes_a[:n], codes_b[:n], cont_b[:n]
        if n < window_frames:
            continue
        try:
            timing = ast.literal_eval(str(d["timing"].item()))
            transcript = str(d["transcript"].item())
            text_codes = _build_asst_text_codes(transcript, timing, n, fps)
        except Exception:
            _, pad_id = get_tokenizer()
            text_codes = [pad_id] * n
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
    tok, pad_id = get_tokenizer()
    print(f"[dlg-bpe] Qwen tokenizer: vocab={tok.vocab_size} pad_id={pad_id}",
          flush=True)
    t0 = time.time()
    for i, (a, b, cont, txt) in enumerate(
            dialogue_text_bpe_iterator(window_frames=200, device=device)):
        if i >= n:
            break
        non_pad = (txt != pad_id).sum().item()
        decoded = tok.decode(txt[txt != pad_id].tolist())
        print(f"[{i}] a={tuple(a.shape)} b={tuple(b.shape)} cont={tuple(cont.shape)} "
              f"txt={tuple(txt.shape)}  {non_pad} text frames = {decoded[:60]!r}",
              flush=True)
    print(f"[dlg-bpe] {n} windows in {time.time()-t0:.1f}s", flush=True)
