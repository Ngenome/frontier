"""Minimal char-level text tokenizer for inner monologue.

40-token vocabulary:
   0:  PAD     (no character at this frame)
   1:  BOS
   2:  EOS
   3-28: a-z   (26 letters)
   29: space
   30: .
   31: ,
   32: ?
   33: !
   34: '
   35-39: reserved

Anything else gets mapped to PAD on input. Lowercased on input.
"""
from __future__ import annotations

PAD = 0
BOS = 1
EOS = 2
LETTER_BASE = 3
SPACE = 29
PERIOD = 30
COMMA = 31
QUESTION = 32
EXCLAIM = 33
APOSTROPHE = 34

VOCAB_SIZE = 40

# Build char → token mapping
CHAR_TO_TOK = {}
for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
    CHAR_TO_TOK[c] = LETTER_BASE + i
CHAR_TO_TOK[" "] = SPACE
CHAR_TO_TOK["."] = PERIOD
CHAR_TO_TOK[","] = COMMA
CHAR_TO_TOK["?"] = QUESTION
CHAR_TO_TOK["!"] = EXCLAIM
CHAR_TO_TOK["'"] = APOSTROPHE

TOK_TO_CHAR = {v: k for k, v in CHAR_TO_TOK.items()}
TOK_TO_CHAR[PAD] = ""
TOK_TO_CHAR[BOS] = "<BOS>"
TOK_TO_CHAR[EOS] = "<EOS>"


def encode(text: str) -> list[int]:
    """Plain-text → list of token ids. Unknown chars are skipped (NOT PAD)."""
    out = []
    for c in text.lower():
        if c in CHAR_TO_TOK:
            out.append(CHAR_TO_TOK[c])
    return out


def decode(tokens: list[int]) -> str:
    """Token ids → text. PAD = empty."""
    return "".join(TOK_TO_CHAR.get(t, "?") for t in tokens)


def interleave_with_frames(text_tokens: list[int], n_frames: int) -> list[int]:
    """Spread M text tokens evenly across N frames. Each frame gets either a
    text token or PAD.

    Returns a list of length n_frames. The text tokens are placed at positions
    floor(i × n_frames / M) for i in [0, M); other positions are PAD.

    This is APPROXIMATE alignment. Without forced ASR alignment we can't do
    better, but the model can still learn phoneme-level structure because
    the text appears in the correct order at roughly the right time.
    """
    out = [PAD] * n_frames
    if not text_tokens:
        return out
    M = len(text_tokens)
    for i, tok in enumerate(text_tokens):
        pos = (i * n_frames) // M
        if pos < n_frames:
            out[pos] = tok
    return out


if __name__ == "__main__":
    import json
    samples = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "I don't know what to say.",
    ]
    for s in samples:
        toks = encode(s)
        print(f"text: {s!r}")
        print(f"  tokens: {toks}")
        print(f"  decoded: {decode(toks)!r}")
        spread = interleave_with_frames(toks, 50)
        print(f"  spread across 50 frames: {spread}")
        print(f"  spread decoded: {decode(spread)!r}")
        print()
