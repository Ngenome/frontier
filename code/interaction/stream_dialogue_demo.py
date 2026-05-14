"""Streaming dialogue demo: v15 in a 200ms micro-turn loop.

The capstone — combines the dialogue model (v15) with the 200ms
micro-turn cadence. Simulates real-time interaction:

  For each 200ms chunk of incoming user audio:
    1. dMel-encode the chunk (~13 frames at hop=256)
    2. Append to the running user-stream context
    3. v15 generates the assistant stream for this chunk, conditioned
       on the full user context + the assistant's own prior output
    4. Measure per-chunk latency
    5. Emit the assistant chunk

At 200ms cadence the per-chunk compute must stay under 200ms.

Output: full streaming conversation (user + generated assistant mixed)
+ per-chunk timing log.
"""
import sys
import os
import time
import json
import torch
import torch.nn.functional as F
import torchaudio

from train_dmel_lm_v15 import DMelLM_v15
from data_dialogue import dialogue_iterator
from dmel import DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v15/stream_demo"
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load("checkpoints/dmel_lm_v15/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # 200ms chunk = sample_rate * 0.2 / hop_length frames
    frames_per_chunk = int(dmel_cfg.sample_rate * 0.2 / dmel_cfg.hop_length)  # ~12-13
    W = cfg["window"]

    # Pull a held-out dialogue window (full user track for the window)
    n_train = cfg["n_buffer"]
    it = dialogue_iterator(window_frames=W, device=device, dmel_cfg=dmel_cfg)
    codes_a = None
    for i, (a, b) in enumerate(it):
        if i < n_train:
            continue
        a_act = (a.float().mean(-1) > 25).float().mean().item()
        b_act = (b.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            codes_a, codes_b_gt = a, b
            break
        if i > n_train + 500:
            codes_a, codes_b_gt = a, b
            break

    T = codes_a.shape[0]
    n_chunks = T // frames_per_chunk
    print(f"[stream] window {T} frames = {n_chunks} chunks of {frames_per_chunk} "
          f"frames (200ms each)", flush=True)

    # Streaming generation
    codes_b = torch.zeros_like(codes_a)
    timings = []
    for c in range(n_chunks):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunk_start = c * frames_per_chunk
        chunk_end = chunk_start + frames_per_chunk
        # Generate assistant frames for this chunk autoregressively
        for t in range(chunk_start, min(chunk_end, T - 1)):
            lo = max(0, t + 1 - W)
            a_ctx = codes_a[lo:t + 1].unsqueeze(0)
            b_ctx = codes_b[lo:t + 1].unsqueeze(0)
            logits = model(a_ctx, b_ctx)
            last = logits[0, -1]
            probs = F.softmax(last.float() / 0.8, dim=-1)
            codes_b[t + 1] = torch.multinomial(probs, num_samples=1).squeeze(-1)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        timings.append(dt)

    times = torch.tensor(timings)
    print(f"[stream] per-chunk latency: mean={times.mean():.1f}ms  "
          f"p90={times.quantile(0.9):.1f}ms  max={times.max():.1f}ms  "
          f"(budget 200ms)", flush=True)
    under = (times < 200).float().mean() * 100
    print(f"[stream] under-budget: {under:.0f}% of chunks", flush=True)

    # Turn-pattern agreement
    gt_sp = codes_b_gt.float().mean(-1) > 25
    gen_sp = codes_b.float().mean(-1) > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    print(f"[stream] turn-pattern agreement: {agree*100:.0f}%", flush=True)

    # Decode + save
    def decode(codes):
        lm = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(lm.squeeze(0))
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    user_wav = decode(codes_a)
    asst_wav = decode(codes_b)
    n = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :n] + asst_wav[..., :n]
    torchaudio.save(os.path.join(out_dir, "stream_user.wav"), user_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "stream_assistant.wav"), asst_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "stream_mixed.wav"), mixed, 16000)
    with open(os.path.join(out_dir, "timing.json"), "w") as f:
        json.dump({"per_chunk_ms": timings, "mean_ms": float(times.mean()),
                   "p90_ms": float(times.quantile(0.9)),
                   "turn_agreement": agree}, f, indent=2)
    print(f"[stream] saved 3 wavs + timing.json in {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
