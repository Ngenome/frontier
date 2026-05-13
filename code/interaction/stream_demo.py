"""End-to-end streaming demo: v3 model + HiFi-GAN + 200ms micro-turn pattern.

Drives the trained v3 dMel-LM through the micro-turn loop on a real
LibriTTS test clip, decoding model output through HiFi-GAN every 200ms.
Measures actual per-chunk latency under realistic conditions.

What this is NOT: v3 is a next-frame predictor, not a dialogue model.
The "model output" is a continuation of the user audio, not a response
to it. The architecture (micro-turn loop, persistent context, HiFi-GAN
vocoder, 200ms cadence) is what's being demoed.

Outputs three things to `out_dir`:
  user_audio.wav   - the full 6s LibriTTS clip we used as "live" input
  model_audio.wav  - the full assistant-side stream (200ms chunks
                     concatenated)
  timing.json      - per-chunk latency measurements
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts import LibriTTSConfig
from test_dmel_lm_v3 import load_v3, dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan, HiFiGanMelConfig


def fetch_test_clip(target_seconds: float, target_sr: int = 16000):
    """Pull a single LibriTTS test clip, resampled to target_sr, trimmed to
    target_seconds. Returns torch.Tensor [n_samples]."""
    from datasets import load_dataset
    print(f"[stream] fetching {target_seconds}s clip from LibriTTS test...",
          flush=True)
    ds = load_dataset("mythicinfinity/libritts_r", "clean",
                      split="test.clean", streaming=True)
    # Grab the first long-enough clip
    for example in ds:
        audio = example["audio"]
        arr = torch.from_numpy(audio["array"]).float()
        sr = audio["sampling_rate"]
        if sr != target_sr:
            arr = torchaudio.transforms.Resample(sr, target_sr)(arr)
        if arr.shape[-1] >= int(target_seconds * target_sr):
            return arr[:int(target_seconds * target_sr)]
    raise RuntimeError("No clip long enough found")


@torch.no_grad()
def run_streaming_session(model, train_cfg, dmel_cfg, vocoder, hg_cfg,
                          user_audio: torch.Tensor, device: str = "cuda",
                          chunk_ms: int = 200,
                          temperature: float = 0.8,
                          greedy: bool = False):
    """Run a streaming session over user_audio in chunk_ms slices.

    Each tick:
      1. take chunk_ms of user audio
      2. dMel-encode it
      3. append to running context
      4. generate same number of "model" frames
      5. HiFi-GAN-decode them to a chunk of output audio
      6. record timing

    Returns (user_pcm, model_pcm, timing_list)."""
    sr = dmel_cfg.sample_rate
    samples_per_chunk = sr * chunk_ms // 1000
    frames_per_chunk = samples_per_chunk // dmel_cfg.hop_length
    n_chunks = user_audio.shape[-1] // samples_per_chunk
    print(f"[stream] running {n_chunks} chunks of {chunk_ms}ms "
          f"({samples_per_chunk} samples each, "
          f"{frames_per_chunk} dMel frames each)", flush=True)

    dmel = DMel(dmel_cfg, device=device)

    # Running context (dMel codes for the model). Build from a warmup
    # of the first ~0.4s of user audio so the model has some history.
    warmup_samples = sr * 400 // 1000
    warmup_wav = user_audio[:warmup_samples].to(device)
    ctx_codes = dmel.encode(warmup_wav)[0]  # [T_warmup, n_mels]
    print(f"[stream] warmup context: {tuple(ctx_codes.shape)} dMel frames",
          flush=True)

    user_chunks_pcm = []
    model_chunks_pcm = []
    timings = []

    for chunk_i in range(n_chunks):
        t_start = time.perf_counter()
        start = chunk_i * samples_per_chunk
        end = start + samples_per_chunk
        if end > user_audio.shape[-1]:
            break
        user_chunk = user_audio[start:end].to(device)

        # 1. dMel encode user chunk
        t_dmel_in = time.perf_counter()
        user_codes = dmel.encode(user_chunk)[0]  # [F, n_mels]
        # Trim to the exact frames_per_chunk (encode may produce +/-1)
        user_codes = user_codes[:frames_per_chunk]
        if user_codes.shape[0] < frames_per_chunk:
            pad = torch.zeros(frames_per_chunk - user_codes.shape[0],
                              user_codes.shape[1], dtype=user_codes.dtype,
                              device=user_codes.device)
            user_codes = torch.cat([user_codes, pad], dim=0)
        dt_dmel_in = (time.perf_counter() - t_dmel_in) * 1000

        # 2. Append user codes to context
        ctx_codes = torch.cat([ctx_codes, user_codes], dim=0)

        # 3. Generate frames_per_chunk frames as model output, conditioned
        # on the running context. Truncate to model's max window.
        t_gen = time.perf_counter()
        model_codes = []
        for _ in range(frames_per_chunk):
            ctx = ctx_codes[-train_cfg.window + 1:].unsqueeze(0)
            logits = model(ctx)
            last = logits[0, -1, :, :]  # [C, V]
            if greedy:
                nxt = last.argmax(dim=-1)
            else:
                probs = F.softmax(last.float() / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            ctx_codes = torch.cat([ctx_codes, nxt.unsqueeze(0)], dim=0)
            model_codes.append(nxt)
        model_codes = torch.stack(model_codes, dim=0)  # [F, n_mels]
        dt_gen = (time.perf_counter() - t_gen) * 1000

        # 4. HiFi-GAN decode model codes → audio chunk
        t_voc = time.perf_counter()
        log_mel = dmel_codes_to_hifigan_ln_mel(model_codes, dmel_cfg)
        wav = vocoder.decode_batch(log_mel.squeeze(0))
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        dt_voc = (time.perf_counter() - t_voc) * 1000

        dt_total = (time.perf_counter() - t_start) * 1000
        timings.append({
            "chunk": chunk_i,
            "ms_total": dt_total,
            "ms_dmel_in": dt_dmel_in,
            "ms_generate": dt_gen,
            "ms_vocode": dt_voc,
            "ctx_len_frames": int(ctx_codes.shape[0]),
        })

        user_chunks_pcm.append(user_chunk.cpu())
        model_chunks_pcm.append(wav.cpu().float().squeeze(0))

        if chunk_i % 5 == 0 or chunk_i < 3:
            print(f"[stream] chunk {chunk_i:3d}/{n_chunks}  "
                  f"total={dt_total:6.1f}ms  "
                  f"(dmel={dt_dmel_in:.1f} gen={dt_gen:.1f} "
                  f"voc={dt_voc:.1f})  "
                  f"ctx={int(ctx_codes.shape[0])} frames", flush=True)

    full_user = torch.cat(user_chunks_pcm, dim=0)
    full_model = torch.cat(model_chunks_pcm, dim=0)
    return full_user, full_model, timings


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v3/stream_demo"
    duration_s = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    os.makedirs(out_dir, exist_ok=True)

    print(f"[stream] device={device}  duration={duration_s}s  out={out_dir}",
          flush=True)

    # Load
    model, train_cfg, dmel_cfg, _ = load_v3("checkpoints/dmel_lm_v3/ckpt.pt", device)
    print(f"[stream] model loaded, hop={dmel_cfg.hop_length}", flush=True)
    vocoder = load_hifigan(device)
    hg_cfg = HiFiGanMelConfig()

    # Pull a clip
    user_audio = fetch_test_clip(target_seconds=duration_s,
                                 target_sr=dmel_cfg.sample_rate)
    print(f"[stream] user audio: {user_audio.shape[-1]} samples "
          f"= {user_audio.shape[-1]/dmel_cfg.sample_rate:.2f}s", flush=True)

    # Run streaming
    full_user, full_model, timings = run_streaming_session(
        model, train_cfg, dmel_cfg, vocoder, hg_cfg,
        user_audio=user_audio, device=device,
    )

    # Save
    torchaudio.save(os.path.join(out_dir, "user_audio.wav"),
                    full_user.unsqueeze(0), dmel_cfg.sample_rate)
    torchaudio.save(os.path.join(out_dir, "model_audio.wav"),
                    full_model.unsqueeze(0), dmel_cfg.sample_rate)
    with open(os.path.join(out_dir, "timing.json"), "w") as f:
        json.dump(timings, f, indent=2)

    # Summary
    times_t = torch.tensor([t["ms_total"] for t in timings])
    print(f"\n[stream] DONE. {len(timings)} chunks processed.", flush=True)
    print(f"[stream]   mean={float(times_t.mean()):.1f}ms  "
          f"p90={float(times_t.quantile(0.9)):.1f}ms  "
          f"max={float(times_t.max()):.1f}ms  "
          f"(budget=200ms)", flush=True)
    under_budget = float((times_t < 200).float().mean()) * 100
    print(f"[stream]   under-budget: {under_budget:.0f}% of chunks", flush=True)
    print(f"\n[stream] files in {out_dir}/:", flush=True)
    print(f"  user_audio.wav     = the input that was streamed in", flush=True)
    print(f"  model_audio.wav    = the model's streaming output", flush=True)
    print(f"  timing.json        = per-chunk latency log", flush=True)


if __name__ == "__main__":
    main()
