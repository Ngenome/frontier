"""Micro-turn streaming loop scaffold for the interaction model.

Validates the *plumbing*, not the model quality. Headline question: can we
drive a 200ms-cadence streaming session with a persistent GPU KV cache and
stay within budget on an L40S?

Architecture (matches ARCHITECTURE.md §1, §2):
  - The MAIN sequence carries ~21 tokens per direction per micro-turn:
      [TIME_TICK, USR_AUDIO, frame0..frame19,
       ASST_TEXT, ASST_AUDIO, aframe0..aframe19]
  - Each audio frame is a SINGLE token in the main sequence. The 80 mel-bin
    codes per frame are emitted by a parallel depth head from that frame's
    hidden state — they do NOT appear in the main sequence.
  - This keeps the main sequence small (~44 tokens / 200ms) so prefill is
    cheap and KV growth is linear.

The stub model is a tiny 2-layer transformer with a real KV cache + a stub
depth head. Enough to measure real prefill costs but small enough to iterate
on the streaming logic.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dmel import DMel, DMelConfig


# ----------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------
VOCAB_TEXT = 32000
VOCAB_AUDIO_FRAMES = 256  # audio "frame" tokens (placeholder slots; depth head emits the mel codes)
N_SPECIAL = 16

TEXT_BASE = 0
AUDIO_FRAME_BASE = VOCAB_TEXT  # 32000
SPECIAL_BASE = VOCAB_TEXT + VOCAB_AUDIO_FRAMES  # 32256
VOCAB_SIZE = SPECIAL_BASE + N_SPECIAL  # 32272

TIME_TICK = SPECIAL_BASE + 0
USR_AUDIO = SPECIAL_BASE + 1
USR_VIDEO = SPECIAL_BASE + 2
ASST_AUDIO = SPECIAL_BASE + 3
ASST_TEXT = SPECIAL_BASE + 4
BOS = SPECIAL_BASE + 5
USR_FRAME = SPECIAL_BASE + 6   # opaque marker token for one user-audio frame
ASST_FRAME = SPECIAL_BASE + 7  # opaque marker token for one assistant-audio frame
PAD = SPECIAL_BASE + 8


# ----------------------------------------------------------------------
# Stub transformer with KV cache
# ----------------------------------------------------------------------
class TinyAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, kv_cache):
        B, T_new, _ = x.shape
        qkv = self.qkv(x).reshape(B, T_new, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if kv_cache is not None:
            k_old, v_old = kv_cache
            k = torch.cat([k_old, k], dim=2)
            v = torch.cat([v_old, v], dim=2)
        new_cache = (k, v)
        T_total = k.size(2)
        causal_offsets = torch.arange(T_new, device=x.device) + (T_total - T_new)
        keys = torch.arange(T_total, device=x.device).unsqueeze(0)
        mask = keys > causal_offsets.unsqueeze(1)
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T_new, self.dim)
        return self.proj(out), new_cache


class TinyBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TinyAttention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.GELU(),
            nn.Linear(dim * mlp_mult, dim),
        )

    def forward(self, x, kv_cache):
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class StubInteractionModel(nn.Module):
    """Tiny backbone + audio depth head + text head.

    Depth head spec: from each frame-token's hidden state, predict 80 mel-bin
    codes in parallel via a small 2-layer MLP per channel (here, a single
    Linear from dim→80*80 reshaped to [80 channels, 80 bins]).
    """

    def __init__(self, dim=256, n_layers=2, n_heads=4,
                 vocab_size=VOCAB_SIZE, max_pos=131072,
                 n_mel_channels=80, n_mel_bins=80):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.n_mel_channels = n_mel_channels
        self.n_mel_bins = n_mel_bins
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_pos, dim)
        self.blocks = nn.ModuleList(TinyBlock(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        # text head (for assistant text — unused in scaffold but defines shape)
        self.text_head = nn.Linear(dim, VOCAB_TEXT, bias=False)
        # depth head: emits 80 mel-channel codes per audio frame's hidden state
        self.depth_head = nn.Linear(dim, n_mel_channels * n_mel_bins, bias=False)

    def forward(self, new_tokens, kv_caches, position_offset=0):
        B, T_new = new_tokens.shape
        pos_ids = torch.arange(position_offset, position_offset + T_new,
                               device=new_tokens.device)
        x = self.embed(new_tokens) + self.pos(pos_ids).unsqueeze(0)
        new_caches = []
        if kv_caches is None:
            kv_caches = [None] * len(self.blocks)
        for blk, cache in zip(self.blocks, kv_caches):
            x, c = blk(x, cache)
            new_caches.append(c)
        h = self.norm(x)  # [B, T_new, dim]
        return h, new_caches

    def depth_codes(self, h_frames: torch.Tensor) -> torch.Tensor:
        """h_frames: [B, n_frames, dim] hidden states at audio-frame positions.
        Returns codes: [B, n_frames, n_mel_channels] int64 in [0, n_mel_bins).
        """
        B, T, _ = h_frames.shape
        logits = self.depth_head(h_frames)  # [B, T, channels*bins]
        logits = logits.view(B, T, self.n_mel_channels, self.n_mel_bins)
        return logits.argmax(dim=-1)


# ----------------------------------------------------------------------
# StreamingSession
# ----------------------------------------------------------------------
@dataclass
class MicroTurnResult:
    tick: int
    n_new_tokens: int
    total_seq_len: int
    elapsed_ms_total: float
    elapsed_ms_dmel: float
    elapsed_ms_forward: float
    elapsed_ms_depth: float
    asst_codes: torch.Tensor  # [20, 80] int


@dataclass
class StreamingSession:
    model: StubInteractionModel
    dmel: DMel
    device: torch.device
    n_frames_per_microturn: int = 20
    kv_caches: Optional[list] = None
    seq_len: int = 0
    tick: int = 0

    @torch.no_grad()
    def push_chunk(self, audio_pcm: torch.Tensor,
                   image_patches: Optional[torch.Tensor] = None
                   ) -> MicroTurnResult:
        t0 = time.perf_counter()

        # 1. dMel encode (the user-audio codes — used for embedding lookup)
        t_dmel_start = time.perf_counter()
        user_codes = self.dmel.encode(audio_pcm)[0]  # [20, 80]
        t_dmel = time.perf_counter() - t_dmel_start

        # 2. Build main-sequence tokens for this micro-turn.
        # Layout:
        #  [TIME_TICK, USR_AUDIO,                            # 2 tokens
        #   USR_FRAME × 20,                                  # 20 tokens (user audio)
        #   ASST_TEXT, ASST_AUDIO,                           # 2 tokens
        #   ASST_FRAME × 20]                                 # 20 tokens (asst audio)
        # = 44 tokens per micro-turn.
        N = self.n_frames_per_microturn
        toks: list[int] = [TIME_TICK, USR_AUDIO] + [USR_FRAME] * N \
                          + [ASST_TEXT, ASST_AUDIO] + [ASST_FRAME] * N

        if image_patches is not None:
            # Insert video patch markers right after USR_AUDIO frames.
            toks = (toks[:2 + N]
                    + [USR_VIDEO]
                    + [PAD] * image_patches.size(0)
                    + toks[2 + N:])

        new_tokens = torch.tensor(toks, dtype=torch.long,
                                  device=self.device).unsqueeze(0)

        # 3. Single forward pass over the whole micro-turn — one prefill.
        t_fwd_start = time.perf_counter()
        h, self.kv_caches = self.model(new_tokens, self.kv_caches,
                                       position_offset=self.seq_len)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_fwd = time.perf_counter() - t_fwd_start

        # 4. Depth head: predict 80 mel codes per assistant audio frame.
        # The last N positions in new_tokens are the ASST_FRAME slots.
        t_depth_start = time.perf_counter()
        h_asst_frames = h[:, -N:, :]  # [1, 20, dim]
        asst_codes = self.model.depth_codes(h_asst_frames)[0]  # [20, 80]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_depth = time.perf_counter() - t_depth_start

        self.seq_len += new_tokens.size(1)
        self.tick += 1
        elapsed_total = time.perf_counter() - t0
        return MicroTurnResult(
            tick=self.tick,
            n_new_tokens=new_tokens.size(1),
            total_seq_len=self.seq_len,
            elapsed_ms_total=elapsed_total * 1000,
            elapsed_ms_dmel=t_dmel * 1000,
            elapsed_ms_forward=t_fwd * 1000,
            elapsed_ms_depth=t_depth * 1000,
            asst_codes=asst_codes,
        )


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
def run_bench(n_chunks: int = 50, device: str = "cuda",
              model_dim: int = 256, model_layers: int = 2,
              warmup: int = 3) -> dict:
    torch.manual_seed(0)
    device_t = torch.device(device)
    cfg = DMelConfig()
    dmel = DMel(cfg, device=device_t)
    model = StubInteractionModel(dim=model_dim, n_layers=model_layers).to(device_t)
    model = model.bfloat16()
    session = StreamingSession(model=model, dmel=dmel, device=device_t)

    times = []
    fwd_times = []
    dmel_times = []
    depth_times = []
    seq_lens = []

    for i in range(n_chunks + warmup):
        if i % 3 == 0:
            chunk = torch.zeros(cfg.samples_per_microturn, device=device_t)
        else:
            t = (torch.arange(cfg.samples_per_microturn, device=device_t).float()
                 / cfg.sample_rate)
            freq = 200 + (i % 7) * 80
            chunk = 0.5 * torch.sin(2 * math.pi * freq * t)
        if device_t.type == "cuda":
            torch.cuda.synchronize()
        result = session.push_chunk(chunk)
        if i >= warmup:
            times.append(result.elapsed_ms_total)
            fwd_times.append(result.elapsed_ms_forward)
            dmel_times.append(result.elapsed_ms_dmel)
            depth_times.append(result.elapsed_ms_depth)
            seq_lens.append(result.total_seq_len)

    tt = torch.tensor(times)
    tokens_per_chunk = (seq_lens[-1] - seq_lens[0]) // (len(seq_lens) - 1) \
        if len(seq_lens) > 1 else seq_lens[0] if seq_lens else 0
    return {
        "n_chunks": len(times),
        "tokens_per_chunk": int(tokens_per_chunk),
        "final_seq_len": seq_lens[-1] if seq_lens else 0,
        "mean_ms": float(tt.mean()),
        "median_ms": float(tt.median()),
        "p90_ms": float(tt.quantile(0.9)),
        "p99_ms": float(tt.quantile(0.99)),
        "max_ms": float(tt.max()),
        "forward_mean_ms": float(torch.tensor(fwd_times).mean()),
        "depth_mean_ms": float(torch.tensor(depth_times).mean()),
        "dmel_mean_ms": float(torch.tensor(dmel_times).mean()),
        "budget_ms": 200,
        "under_budget_pct": float(((tt < 200).float()).mean() * 100),
        "param_count": sum(p.numel() for p in model.parameters()),
    }


if __name__ == "__main__":
    import json
    import sys

    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    n_chunks = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    model_dim = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    model_layers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    print(f"[microturn] device={device} n_chunks={n_chunks} "
          f"dim={model_dim} layers={model_layers}", flush=True)
    print(f"[microturn] vocab: text={VOCAB_TEXT} audio_frames={VOCAB_AUDIO_FRAMES} "
          f"special={N_SPECIAL} total={VOCAB_SIZE}", flush=True)
    stats = run_bench(n_chunks=n_chunks, device=device,
                      model_dim=model_dim, model_layers=model_layers)
    print(json.dumps(stats, indent=2))
    print()
    if stats["p90_ms"] < 200:
        print(f"[microturn] PASS: p90={stats['p90_ms']:.1f}ms < 200ms budget "
              f"(under-budget {stats['under_budget_pct']:.0f}%)", flush=True)
    else:
        print(f"[microturn] OVER BUDGET: p90={stats['p90_ms']:.1f}ms >= 200ms",
              flush=True)
