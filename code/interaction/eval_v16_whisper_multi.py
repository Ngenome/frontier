"""Generate N v16-family long-form clips on held-out dialogues and Whisper
each. Apples-to-apples vs v16_xl: same held-out dir, same window cap,
same Whisper config.

Usage:
  python eval_v16_whisper_multi.py [ckpt.pt] [n_clips]

Examples:
  python eval_v16_whisper_multi.py checkpoints/dmel_lm_v16_xl/ckpt.pt 5
  python eval_v16_whisper_multi.py checkpoints/dmel_lm_v16_xxl/ckpt.pt 5
"""
import os, sys, glob
import torch
import torch.nn.functional as F
import numpy as np
import torchaudio
import whisper

from train_dmel_lm_v16 import DMelLM_v15
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan

DEFAULT_CKPT = "checkpoints/dmel_lm_v16_xl/ckpt.pt"
HELDOUT_DIR = "data/synth_dialogue_heldout"


@torch.no_grad()
def generate_full(model, W, codes_a, temperature=0.8):
    T, _ = codes_a.shape
    codes_b = torch.zeros_like(codes_a)
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        logits = model(codes_a[lo:t+1].unsqueeze(0), codes_b[lo:t+1].unsqueeze(0))
        probs = F.softmax(logits[0, -1].float() / temperature, dim=-1)
        codes_b[t+1] = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return codes_b


@torch.no_grad()
def main():
    device = "cuda"
    ckpt = DEFAULT_CKPT
    n_clips = 5
    seed = 0
    for a in sys.argv[1:]:
        if a.endswith(".pt"):
            ckpt = a
        elif a.startswith("seed="):
            seed = int(a.split("=", 1)[1])
        elif a.isdigit():
            n_clips = int(a)
    temp = float(os.environ.get("FRONTIER_EVAL_TEMP", "0.8"))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[whisper-multi] ckpt={ckpt}  n_clips={n_clips}  seed={seed}  temp={temp}", flush=True)

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    W = cfg["window"]
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=W).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)
    voc = load_hifigan(device)
    wh = whisper.load_model("small", device=device)

    files = sorted(glob.glob(f"{HELDOUT_DIR}/dialogue_*.npz"))
    np.random.default_rng(7).shuffle(files)

    tag = os.path.basename(os.path.dirname(ckpt))   # e.g. dmel_lm_v16_xxl
    suffix = ""
    if seed != 0: suffix += f"_seed{seed}"
    if abs(temp - 0.8) > 1e-6: suffix += f"_t{temp}"
    sub = "multi_audio" + suffix
    out_dir = os.path.join("checkpoints", tag, sub)
    os.makedirs(out_dir, exist_ok=True)
    logprobs = []
    used = 0
    for i, f in enumerate(files):
        if used >= n_clips:
            break
        d = np.load(f, allow_pickle=True)
        track_a = resampler(torch.from_numpy(d["track_a"].astype(np.float32)).to(device))
        codes_a = dmel.encode(track_a)[0]
        if codes_a.size(0) < W * 2:
            continue
        codes_a = codes_a[:min(750, codes_a.size(0))]  # ~12s cap
        gen_b = generate_full(model, W, codes_a, temperature=temp)
        ln_a = dmel_codes_to_hifigan_ln_mel(codes_a, dmel_cfg)
        ln_b = dmel_codes_to_hifigan_ln_mel(gen_b, dmel_cfg)
        wav_a = voc.decode_batch(ln_a.squeeze(0).float())
        wav_b = voc.decode_batch(ln_b.squeeze(0).float())
        wav_a = (wav_a.squeeze(1) if wav_a.dim() == 3 else wav_a).cpu().float()
        wav_b = (wav_b.squeeze(1) if wav_b.dim() == 3 else wav_b).cpu().float()
        p_gen = f"{out_dir}/win{used}_gen.wav"
        torchaudio.save(p_gen, wav_b, 16000)
        torchaudio.save(f"{out_dir}/win{used}_user.wav", wav_a, 16000)
        mlen = min(wav_a.shape[-1], wav_b.shape[-1])
        torchaudio.save(f"{out_dir}/win{used}_mixed.wav",
                        wav_a[..., :mlen] + wav_b[..., :mlen], 16000)
        r = wh.transcribe(p_gen, language="en", fp16=True, no_speech_threshold=0.6)
        segs = r["segments"]
        lp = sum(s["avg_logprob"] for s in segs) / len(segs) if segs else float("nan")
        logprobs.append(lp)
        txt = r["text"][:80]
        print(f"[win{used}] logprob={lp:.3f}  text: {txt!r}", flush=True)
        used += 1

    lps = [x for x in logprobs if x == x]
    if lps:
        mean = sum(lps) / len(lps)
        print(f"\n[summary] {tag} mean Whisper logprob across {len(lps)} clips: "
              f"{mean:.3f}  (real LibriTTS reference: -0.28)")


if __name__ == "__main__":
    main()
