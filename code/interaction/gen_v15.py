"""Generate a dialogue with v15: given the user stream, the model produces
the assistant stream autoregressively.

Procedure:
  1. Take a held-out dialogue's track_a (user) → dMel codes_a
  2. Initialize codes_b as all-silence
  3. For t in 0..T: model(codes_a, codes_b) → predict b[t+1], fill it in
  4. Decode codes_a and generated codes_b via HiFi-GAN, save:
     - user.wav        (real user stream)
     - assistant.wav   (model-generated assistant stream)
     - mixed.wav       (both summed — the "conversation")

The interesting thing to listen for: does the assistant produce speech-
energy at the RIGHT times (when it's its turn) and silence when the
user is talking?
"""
import sys
import os
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np

from train_dmel_lm_v15 import DMelLM_v15
from data_dialogue import dialogue_iterator
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


@torch.no_grad()
def generate_assistant(model, cfg, codes_a, temperature=0.8, device="cuda"):
    """Given user stream codes_a [T, C], autoregressively generate codes_b."""
    T, C = codes_a.shape
    W = cfg["window"]
    codes_b = torch.zeros_like(codes_a)  # start all-silence
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        a_ctx = codes_a[lo:t + 1].unsqueeze(0)
        b_ctx = codes_b[lo:t + 1].unsqueeze(0)
        logits = model(a_ctx, b_ctx)  # [1, ctx, C, V]
        last = logits[0, -1]  # [C, V]
        probs = F.softmax(last.float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [C]
        codes_b[t + 1] = nxt
    return codes_b


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v15/audio"
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load("checkpoints/dmel_lm_v15/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # Grab a held-out window WITH real turn-taking (both A and B active
    # 25-75%, i.e. a genuine turn transition — not a monologue).
    n_train = cfg["n_buffer"]
    it = dialogue_iterator(window_frames=cfg["window"], device=device, dmel_cfg=dmel_cfg)
    codes_a = codes_b_gt = None
    for i, (a, b) in enumerate(it):
        if i < n_train:
            continue
        a_act = (a.float().mean(-1) > 25).float().mean().item()
        b_act = (b.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            codes_a, codes_b_gt = a, b
            print(f"[gen-v15] picked transition window {i}: "
                  f"user {a_act*100:.0f}% / asst {b_act*100:.0f}%", flush=True)
            break
        if i > n_train + 500:
            # fallback: take any held-out window
            codes_a, codes_b_gt = a, b
            break
    if codes_a is None:
        print("[gen-v15] could not get held-out window", flush=True)
        return

    # GT analysis
    a_energy = codes_a.float().mean(-1)
    b_energy_gt = codes_b_gt.float().mean(-1)
    print(f"[gen-v15] window: {codes_a.shape[0]} frames", flush=True)
    print(f"[gen-v15] GT: user active {(a_energy>25).float().mean()*100:.0f}%  "
          f"asst active {(b_energy_gt>25).float().mean()*100:.0f}%", flush=True)

    # Generate assistant stream
    print(f"[gen-v15] generating assistant stream autoregressively...", flush=True)
    codes_b_gen = generate_assistant(model, cfg, codes_a, temperature=0.8, device=device)
    b_energy_gen = codes_b_gen.float().mean(-1)
    print(f"[gen-v15] GEN: asst active {(b_energy_gen>25).float().mean()*100:.0f}%",
          flush=True)
    # Turn-taking: does generated assistant speak when GT assistant speaks?
    gt_sp = b_energy_gt > 25
    gen_sp = b_energy_gen > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    print(f"[gen-v15] turn-pattern agreement gen-vs-GT: {agree*100:.0f}%", flush=True)

    # Decode all three streams via HiFi-GAN
    def decode(codes):
        lm = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(lm.squeeze(0))
        if w.dim() == 3:
            w = w.squeeze(1)
        return w.cpu().float()

    user_wav = decode(codes_a)
    asst_wav = decode(codes_b_gen)
    asst_gt_wav = decode(codes_b_gt)
    n = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :n] + asst_wav[..., :n]

    torchaudio.save(os.path.join(out_dir, "user.wav"), user_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "assistant_generated.wav"), asst_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "assistant_groundtruth.wav"), asst_gt_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "mixed_conversation.wav"), mixed, 16000)
    print(f"[gen-v15] saved 4 wavs in {out_dir}/", flush=True)
    print(f"  user.wav                  = real user stream", flush=True)
    print(f"  assistant_generated.wav   = v15's generated response stream", flush=True)
    print(f"  assistant_groundtruth.wav = what the assistant actually said", flush=True)
    print(f"  mixed_conversation.wav    = user + generated assistant", flush=True)


if __name__ == "__main__":
    main()
