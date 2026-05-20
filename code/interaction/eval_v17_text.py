"""Eval v17_text checkpoint: generate audio + inner monologue text
autoregressively, then run Whisper on the audio for intelligibility,
print the inner-monologue text the model produced for each clip.

Usage: python eval_v17_text.py <ckpt.pt> [n_clips]
"""
import os, sys, glob
import torch
import torch.nn.functional as F
import numpy as np
import torchaudio
import whisper

from train_v17_text import V17TextLM
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan
import text_tokenizer as ttk

HELDOUT_DIR = "data/synth_dialogue_heldout"


@torch.no_grad()
def generate_full(model, W, codes_a, temperature=0.8):
    """Generate assistant audio codes AND text tokens autoregressively."""
    T, _ = codes_a.shape
    codes_b = torch.zeros_like(codes_a)
    text_b = torch.zeros(T, dtype=torch.long, device=codes_a.device)
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        h = model.hidden(
            codes_a[lo:t+1].unsqueeze(0),
            codes_b[lo:t+1].unsqueeze(0),
            text_b[lo:t+1].unsqueeze(0),
        )
        last = h[0, -1]
        # Sample audio frame
        a_logits = model.depth_head(last).view(model.n_channels, model.n_bins)
        a_probs = F.softmax(a_logits.float() / temperature, dim=-1)
        codes_b[t+1] = torch.multinomial(a_probs, num_samples=1).squeeze(-1)
        # Sample text token (greedy — text vocab tiny, want most-likely word)
        t_logits = model.text_head(last).float()
        text_b[t+1] = t_logits.argmax(dim=-1)
    return codes_b, text_b


def decode_text(text_codes):
    """Convert per-frame text codes to readable string (collapse PAD runs)."""
    chars = []
    prev = None
    for tok in text_codes.tolist():
        if tok == ttk.PAD:
            prev = None
            continue
        if tok == prev:
            continue
        if tok in ttk.TOK_TO_CHAR:
            chars.append(ttk.TOK_TO_CHAR[tok])
        prev = tok
    return "".join(chars)


@torch.no_grad()
def main():
    device = "cuda"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/v17_text_24l_30k/ckpt.pt"
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    temp = float(os.environ.get("FRONTIER_EVAL_TEMP", "0.8"))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[eval_v17_text] ckpt={ckpt} n={n_clips} seed={seed} temp={temp}", flush=True)

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    W = cfg["window"]
    model = V17TextLM(dim=cfg["dim"], n_layers=cfg["n_layers"],
                      n_heads=cfg["n_heads"], n_text=cfg["n_text"],
                      max_seq=W).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()

    dmel = DMel(dmel_cfg, device=device)
    resampler = torchaudio.transforms.Resample(24000, dmel_cfg.sample_rate).to(device)
    voc = load_hifigan(device)
    wh = whisper.load_model("small", device=device)

    files = sorted(glob.glob(f"{HELDOUT_DIR}/dialogue_*.npz"))
    np.random.default_rng(7).shuffle(files)

    tag = os.path.basename(os.path.dirname(ckpt))
    suffix = ""
    if seed != 0: suffix += f"_seed{seed}"
    if abs(temp - 0.8) > 1e-6: suffix += f"_t{temp}"
    if os.environ.get("FRONTIER_ZERO_USER") == "1": suffix += "_zero"
    sub = "multi_audio" + suffix
    out_dir = os.path.join("checkpoints", tag, sub)
    os.makedirs(out_dir, exist_ok=True)

    used = 0
    lps = []
    for f in files:
        if used >= n_clips:
            break
        d = np.load(f, allow_pickle=True)
        ta = d["track_a"]
        if ta.dtype == np.int16:
            ta = ta.astype(np.float32) / 32767.0
        track_a = resampler(torch.from_numpy(ta.astype(np.float32)).to(device))
        codes_a = dmel.encode(track_a)[0]
        if codes_a.size(0) < W * 2:
            continue
        codes_a = codes_a[:min(750, codes_a.size(0))]
        if os.environ.get("FRONTIER_ZERO_USER") == "1":
            codes_a_in = torch.zeros_like(codes_a)
        else:
            codes_a_in = codes_a
        gen_b, text_b = generate_full(model, W, codes_a_in, temperature=temp)
        ln_b = dmel_codes_to_hifigan_ln_mel(gen_b, dmel_cfg)
        wav_b = voc.decode_batch(ln_b.squeeze(0).float())
        wav_b = (wav_b.squeeze(1) if wav_b.dim() == 3 else wav_b).cpu().float()
        p_gen = f"{out_dir}/win{used}_gen.wav"
        torchaudio.save(p_gen, wav_b, 16000)
        # also user audio for reference
        ln_a = dmel_codes_to_hifigan_ln_mel(codes_a, dmel_cfg)
        wav_a = voc.decode_batch(ln_a.squeeze(0).float())
        wav_a = (wav_a.squeeze(1) if wav_a.dim() == 3 else wav_a).cpu().float()
        torchaudio.save(f"{out_dir}/win{used}_user.wav", wav_a, 16000)
        mlen = min(wav_a.shape[-1], wav_b.shape[-1])
        torchaudio.save(f"{out_dir}/win{used}_mixed.wav",
                        wav_a[..., :mlen] + wav_b[..., :mlen], 16000)

        r = wh.transcribe(p_gen, language="en", fp16=True, no_speech_threshold=0.6)
        segs = r["segments"]
        lp = (sum(s["avg_logprob"] for s in segs) / len(segs)) if segs else float("nan")
        lps.append(lp)
        whisper_text = r["text"][:80]
        inner = decode_text(text_b)[:80]
        print(f"[win{used}] audio_lp={lp:+.3f}", flush=True)
        print(f"   whisper: {whisper_text!r}", flush=True)
        print(f"   inner:   {inner!r}", flush=True)
        used += 1

    clean = [x for x in lps if x == x]
    if clean:
        mean = sum(clean) / len(clean)
        print(f"\n[summary] {tag} audio Whisper logprob across "
              f"{len(clean)} clips: {mean:.3f}  (real LibriTTS: -0.28)",
              flush=True)


if __name__ == "__main__":
    main()
