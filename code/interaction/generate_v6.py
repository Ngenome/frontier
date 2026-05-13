"""Generate v6 continuation audio via HiFi-GAN, matching v3's generate script.

v6 has the text head, so generation also picks text tokens at each step
(usually PAD). The audio side is what we vocode.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
import torchaudio

from dmel import DMel, DMelConfig
from data_libritts_aligned import aligned_text_audio_iterator
from data_libritts import LibriTTSConfig
from train_dmel_lm_v4 import DMelLM_v4
from train_dmel_lm_v6 import TrainV6Config
from hifigan_ceiling import load_hifigan
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
import text_tokenizer as ttk


def load_v6(ckpt_path, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainV6Config(**ckpt["cfg"])
    dmel_cfg = DMelConfig(**ckpt["dmel_cfg"])
    model = DMelLM_v4(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                      max_seq=cfg.window).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, dmel_cfg


@torch.no_grad()
def generate_v6(model, cfg, seed_audio, seed_text,
                n_new_frames, temperature=0.8, device="cuda"):
    """Generate continuation. seed_audio: [T_seed, n_mels], seed_text: [T_seed]."""
    out_audio = seed_audio.clone()
    out_text = seed_text.clone()
    for _ in range(n_new_frames):
        ctx_a = out_audio[-cfg.window + 1:].unsqueeze(0)
        ctx_t = out_text[-cfg.window + 1:].unsqueeze(0)
        a_logits, t_logits = model(ctx_a, ctx_t)
        # Sample next audio frame codes (per-channel)
        a_last = a_logits[0, -1, :, :]  # [C, V]
        a_probs = F.softmax(a_last.float() / temperature, dim=-1)
        a_next = torch.multinomial(a_probs, num_samples=1).squeeze(-1)
        # Sample next text token (mostly PAD)
        t_last = t_logits[0, -1, :]
        t_probs = F.softmax(t_last.float() / temperature, dim=-1)
        t_next = torch.multinomial(t_probs, num_samples=1).squeeze(-1)
        out_audio = torch.cat([out_audio, a_next.unsqueeze(0)], dim=0)
        out_text = torch.cat([out_text, t_next.unsqueeze(0)], dim=0)
    return out_audio, out_text


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v6/ckpt.pt"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "checkpoints/dmel_lm_v6/audio"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[gen-v6] device={device} ckpt={ckpt}", flush=True)
    model, cfg, dmel_cfg = load_v6(ckpt, device)
    print(f"[gen-v6] {sum(p.numel() for p in model.parameters())/1e6:.0f}M params, "
          f"hop={dmel_cfg.hop_length}", flush=True)

    # Pull seed from LibriTTS test
    print(f"[gen-v6] fetching seed (with aligned text) from test.clean...",
          flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = aligned_text_audio_iterator(window_frames=cfg.window, device=device,
                                      dmel_cfg=dmel_cfg, data_cfg=data_cfg,
                                      progress_every=2)
    seed_audio, seed_text = next(it)
    n_seed = 40
    seed_audio = seed_audio[:n_seed]
    seed_text = seed_text[:n_seed]
    seed_text_str = ttk.decode(seed_text.tolist())
    seed_s = n_seed * dmel_cfg.hop_length / dmel_cfg.sample_rate
    print(f"[gen-v6] seed: {n_seed} frames ({seed_s:.2f}s)  text: {seed_text_str!r}",
          flush=True)

    # Generate
    n_new = 125  # ~2s
    print(f"[gen-v6] generating {n_new} continuation frames ({n_new * dmel_cfg.hop_length / dmel_cfg.sample_rate:.2f}s)...",
          flush=True)
    full_audio, full_text = generate_v6(model, cfg, seed_audio, seed_text,
                                          n_new_frames=n_new, temperature=0.8,
                                          device=device)
    gen_text_part = full_text[n_seed:]
    print(f"[gen-v6] generated text codes: "
          f"{ttk.decode(gen_text_part.tolist())!r}", flush=True)

    # Decode via HiFi-GAN (native, no interp)
    vocoder = load_hifigan(device)
    log_mel = dmel_codes_to_hifigan_ln_mel(full_audio, dmel_cfg)
    with torch.no_grad():
        wav = vocoder.decode_batch(log_mel.squeeze(0))
    if wav.dim() == 3:
        wav = wav.squeeze(1)
    seed_log_mel = dmel_codes_to_hifigan_ln_mel(seed_audio, dmel_cfg)
    with torch.no_grad():
        seed_wav = vocoder.decode_batch(seed_log_mel.squeeze(0))
    if seed_wav.dim() == 3:
        seed_wav = seed_wav.squeeze(1)

    torchaudio.save(os.path.join(out_dir, "seed.wav"),
                    seed_wav.cpu().float(), dmel_cfg.sample_rate)
    torchaudio.save(os.path.join(out_dir, "continuation.wav"),
                    wav.cpu().float(), dmel_cfg.sample_rate)
    print(f"[gen-v6] saved seed.wav + continuation.wav in {out_dir}/",
          flush=True)


if __name__ == "__main__":
    main()
