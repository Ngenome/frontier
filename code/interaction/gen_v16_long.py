"""Generate a FULL-LENGTH dialogue with v15 (not just one 200-frame window).

v15's training window is 200 frames (~2.56s) but generation can slide
the context window arbitrarily — the model always sees the last 200
frames. This script takes a complete held-out dialogue (often 30-80s),
generates the assistant stream over the whole thing, and decodes it.

Lets us judge whether the generated assistant audio actually sounds
like sustained speech, not just a 2.5s snippet.
"""
import sys
import os
import time
import glob
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np

from train_dmel_lm_v16 import DMelLM_v15
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


@torch.no_grad()
def generate_full(model, W, codes_a, temperature=0.8, device="cuda"):
    """Slide a W-frame context window across the full user stream,
    generating the assistant stream frame by frame."""
    T, C = codes_a.shape
    codes_b = torch.zeros_like(codes_a)
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        a_ctx = codes_a[lo:t + 1].unsqueeze(0)
        b_ctx = codes_b[lo:t + 1].unsqueeze(0)
        logits = model(a_ctx, b_ctx)
        last = logits[0, -1]
        probs = F.softmax(last.float() / temperature, dim=-1)
        codes_b[t + 1] = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return codes_b


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v16/audio_long"
    # which held-out dialogue file index (high index = definitely not in
    # training, since trainer used the first ~4096 windows from shuffled files)
    dialogue_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 450
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load("checkpoints/dmel_lm_v16/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    W = cfg["window"]
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=W).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)
    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)

    # Load a full dialogue file directly
    files = sorted(glob.glob("data/synth_dialogue/dialogue_*.npz"))
    f = files[min(dialogue_idx, len(files) - 1)]
    print(f"[long] dialogue file: {f}", flush=True)
    d = np.load(f, allow_pickle=True)
    track_a = resampler(torch.from_numpy(d["track_a"].astype(np.float32)).to(device))
    track_b = resampler(torch.from_numpy(d["track_b"].astype(np.float32)).to(device))
    codes_a = dmel.encode(track_a)[0]
    codes_b_gt = dmel.encode(track_b)[0]
    n = min(codes_a.size(0), codes_b_gt.size(0))
    codes_a, codes_b_gt = codes_a[:n], codes_b_gt[:n]
    dur = n * dmel_cfg.hop_length / dmel_cfg.sample_rate
    print(f"[long] full dialogue: {n} frames = {dur:.1f}s", flush=True)
    try:
        print(f"[long] transcript:\n{d['transcript'].item()[:300]}", flush=True)
    except Exception:
        pass

    t0 = time.time()
    codes_b_gen = generate_full(model, W, codes_a, temperature=0.8, device=device)
    print(f"[long] generated in {time.time()-t0:.1f}s", flush=True)

    # Turn-pattern agreement
    gt_sp = codes_b_gt.float().mean(-1) > 25
    gen_sp = codes_b_gen.float().mean(-1) > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    print(f"[long] turn-pattern agreement (gen vs GT): {agree*100:.0f}%", flush=True)
    print(f"[long] GT asst active {gt_sp.float().mean()*100:.0f}%  "
          f"GEN asst active {gen_sp.float().mean()*100:.0f}%", flush=True)

    def decode(codes):
        lm = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(lm.squeeze(0))
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    user_wav = decode(codes_a)
    asst_wav = decode(codes_b_gen)
    asst_gt_wav = decode(codes_b_gt)
    m = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :m] + asst_wav[..., :m]
    torchaudio.save(os.path.join(out_dir, "long_user.wav"), user_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "long_assistant_generated.wav"), asst_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "long_assistant_groundtruth.wav"), asst_gt_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "long_mixed.wav"), mixed, 16000)
    print(f"[long] saved 4 wavs ({dur:.1f}s each) in {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
