"""Like eval_v17_text but also captures ground-truth assistant text per clip.
Outputs lines:
  [winN] audio_lp=...
     whisper: '...'
     inner:   '...'
     gt:      '...'   <- ground truth speaker-B text for the first 12s
"""
import ast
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

HELDOUT_DIR = os.environ.get("FRONTIER_EVAL_DIR", "data/synth_dialogue_heldout")


@torch.no_grad()
def generate_full(model, W, codes_a, temperature=0.8):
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
        a_logits = model.depth_head(last).view(model.n_channels, model.n_bins)
        a_probs = F.softmax(a_logits.float() / temperature, dim=-1)
        codes_b[t+1] = torch.multinomial(a_probs, num_samples=1).squeeze(-1)
        t_logits = model.text_head(last).float()
        text_b[t+1] = t_logits.argmax(dim=-1)
    return codes_b, text_b


def decode_text(text_codes):
    chars, prev = [], None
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


def gt_assistant_text(npz_dict, max_sec):
    """Return the speaker-B transcript lines whose timing starts within max_sec."""
    try:
        timing = ast.literal_eval(str(npz_dict["timing"].item()))
        transcript = str(npz_dict["transcript"].item())
    except Exception:
        return ""
    lines = transcript.split("\n")
    out = []
    for i, seg in enumerate(timing):
        if seg["speaker"] != "B":
            continue
        if i >= len(lines):
            break
        if seg["start"] < max_sec:
            out.append(lines[i].strip())
    return " ".join(out)


@torch.no_grad()
def main():
    device = "cuda"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/v18_text_warm_r17/ckpt.pt"
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    temp = float(os.environ.get("FRONTIER_EVAL_TEMP", "0.5"))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[eval_gt] ckpt={ckpt} n={n_clips} seed={seed} temp={temp}", flush=True)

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

    used = 0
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
        # 12 sec at 16kHz/hop=256 = 750 frames
        clip_sec = codes_a.size(0) * dmel_cfg.hop_length / dmel_cfg.sample_rate
        gt = gt_assistant_text(d, clip_sec)
        if os.environ.get("FRONTIER_ZERO_USER") == "1":
            codes_a_in = torch.zeros_like(codes_a)
        elif (drop_frac := float(os.environ.get("FRONTIER_USER_DROP_FRAC", "0"))) > 0:
            keep = (torch.rand(codes_a.size(0), 1, device=codes_a.device) >= drop_frac).long()
            codes_a_in = codes_a * keep
        else:
            codes_a_in = codes_a
        gen_b, text_b = generate_full(model, W, codes_a_in, temperature=temp)
        ln_b = dmel_codes_to_hifigan_ln_mel(gen_b, dmel_cfg)
        wav_b = voc.decode_batch(ln_b.squeeze(0).float())
        wav_b = (wav_b.squeeze(1) if wav_b.dim() == 3 else wav_b).cpu().float()
        tmp = f"/tmp/_gt_{used}.wav"
        torchaudio.save(tmp, wav_b, 16000)
        r = wh.transcribe(tmp, language="en", fp16=True, no_speech_threshold=0.6)
        segs = r["segments"]
        lp = (sum(s["avg_logprob"] for s in segs) / len(segs)) if segs else float("nan")
        whisper_text = r["text"][:120]
        inner = decode_text(text_b)[:120]
        print(f"[win{used}] audio_lp={lp:+.3f}", flush=True)
        print(f"   whisper: {whisper_text!r}", flush=True)
        print(f"   inner:   {inner!r}", flush=True)
        print(f"   gt:      {gt[:120]!r}", flush=True)
        used += 1


if __name__ == "__main__":
    main()
