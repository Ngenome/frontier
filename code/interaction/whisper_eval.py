"""Whisper-based intelligibility eval across all our checkpoints.

For each checkpoint:
  1. Generate 3 seconds of model continuation from a real LibriTTS test seed
  2. Decode via FIXED dMel→HiFi-GAN pipeline
  3. Run Whisper-small ASR on the model's continuation portion
  4. Print what Whisper transcribed

Hard test: if Whisper outputs garbage or empty string, model produces
unintelligible babble. If Whisper transcribes real words, the model has
learned recognizable phonemes.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
import torchaudio

import whisper

from train_dmel_lm import DMelLM
from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMelConfig
from test_dmel_lm_v3 import generate_v3, dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


CHECKPOINTS = [
    ("v3", "checkpoints/dmel_lm_v3/ckpt.pt"),
    ("v8", "checkpoints/dmel_lm_v8/ckpt.pt"),
    ("v9", "checkpoints/dmel_lm_v9/ckpt.pt"),
    ("v10", "checkpoints/dmel_lm_v10/ckpt.pt"),
]


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM(dim=cfg["dim"], n_layers=cfg["n_layers"],
                   n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, dmel_cfg


def main():
    device = "cuda"
    print(f"[whisper-eval] loading Whisper-small...", flush=True)
    whisper_model = whisper.load_model("small", device=device)
    print(f"[whisper-eval] loading HiFi-GAN...", flush=True)
    vocoder = load_hifigan(device)

    # Get a single seed clip we'll reuse across all checkpoints
    print(f"[whisper-eval] fetching seed clip from LibriTTS test...", flush=True)
    dmel_cfg_ref = DMelConfig.hifigan_compatible()
    it = dmel_iterator(window_frames=160, device=device,
                       dmel_cfg=dmel_cfg_ref,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    seed_full = next(it)
    seed = seed_full[:40]  # 0.64s seed

    results = []

    for name, ckpt_path in CHECKPOINTS:
        print(f"\n[whisper-eval] === {name} === {ckpt_path}", flush=True)
        if not os.path.exists(ckpt_path):
            print(f"  MISSING, skipping", flush=True)
            continue
        model, cfg, dmel_cfg = load_model(ckpt_path, device)
        class C: pass
        c = C(); c.window = cfg["window"]

        # Generate 188 frames = ~3s at hop=256
        full = generate_v3(model, c, seed, n_new_frames=188, temperature=0.8,
                            greedy=False, device=device)

        # Decode ONLY the model's generated portion (no real seed audio)
        gen_codes = full[40:]
        log_mel = dmel_codes_to_hifigan_ln_mel(gen_codes, dmel_cfg)
        with torch.no_grad():
            wav = vocoder.decode_batch(log_mel.squeeze(0))
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        wav_np = wav.squeeze().cpu().float().numpy()

        # Run Whisper
        result = whisper_model.transcribe(
            wav_np, language="en", verbose=None,
            condition_on_previous_text=False,
        )
        text = result["text"].strip()
        # Average segment confidence
        avg_logprob = 0.0
        if result.get("segments"):
            avg_logprob = sum(s.get("avg_logprob", 0) for s in result["segments"]) \
                          / len(result["segments"])

        print(f"  Whisper transcribed: {text!r}", flush=True)
        print(f"  avg_logprob: {avg_logprob:.3f}  "
              f"(closer to 0 = more confident)", flush=True)
        results.append({"name": name, "text": text, "avg_logprob": avg_logprob})

        del model
        torch.cuda.empty_cache()

    print(f"\n[whisper-eval] === SUMMARY ===")
    for r in results:
        print(f"  {r['name']:4s}  logprob={r['avg_logprob']:+.3f}  "
              f"text: {r['text']!r}")


if __name__ == "__main__":
    main()
