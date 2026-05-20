"""v16 (audio-only) with ground-truth comparison. Emits per-clip
audio_lp, whisper, gt for w<>g CER computation."""
import ast, glob, os, sys
import numpy as np
import torch, torch.nn.functional as F, torchaudio, whisper

from train_dmel_lm_v16 import DMelLM_v15
from dmel import DMel, DMelConfig
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan

HELDOUT_DIR = os.environ.get("FRONTIER_EVAL_DIR", "data/synth_dialogue_heldout")


@torch.no_grad()
def gen(model, W, codes_a, temperature):
    T, _ = codes_a.shape
    codes_b = torch.zeros_like(codes_a)
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        logits = model(codes_a[lo:t+1].unsqueeze(0), codes_b[lo:t+1].unsqueeze(0))
        probs = F.softmax(logits[0, -1].float() / temperature, dim=-1)
        codes_b[t+1] = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return codes_b


def gt_b_text(d, max_sec):
    timing = ast.literal_eval(str(d["timing"].item()))
    transcript = str(d["transcript"].item())
    lines = transcript.split("\n")
    out = []
    for i, seg in enumerate(timing):
        if seg["speaker"] != "B" or i >= len(lines): continue
        if seg["start"] < max_sec:
            out.append(lines[i].strip())
    return " ".join(out)


@torch.no_grad()
def main():
    device = "cuda"
    ckpt = sys.argv[1]
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    temp = float(os.environ.get("FRONTIER_EVAL_TEMP", "0.5"))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[eval_v16_gt] ckpt={ckpt} n={n_clips} seed={seed} temp={temp}")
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
    used = 0
    for f in files:
        if used >= n_clips: break
        d = np.load(f, allow_pickle=True)
        ta = d["track_a"]
        if ta.dtype == np.int16: ta = ta.astype(np.float32) / 32767.0
        track_a = resampler(torch.from_numpy(ta.astype(np.float32)).to(device))
        codes_a = dmel.encode(track_a)[0]
        if codes_a.size(0) < W * 2: continue
        codes_a = codes_a[:min(750, codes_a.size(0))]
        clip_sec = codes_a.size(0) * dmel_cfg.hop_length / dmel_cfg.sample_rate
        gt = gt_b_text(d, clip_sec)
        if os.environ.get("FRONTIER_ZERO_USER") == "1":
            codes_a_in = torch.zeros_like(codes_a)
        else:
            codes_a_in = codes_a
        gen_b = gen(model, W, codes_a_in, temp)
        ln_b = dmel_codes_to_hifigan_ln_mel(gen_b, dmel_cfg)
        wav_b = voc.decode_batch(ln_b.squeeze(0).float())
        wav_b = (wav_b.squeeze(1) if wav_b.dim() == 3 else wav_b).cpu().float()
        tmp = f"/tmp/_v16gt_{used}.wav"
        torchaudio.save(tmp, wav_b, 16000)
        r = wh.transcribe(tmp, language="en", fp16=True, no_speech_threshold=0.6)
        segs = r["segments"]
        lp = (sum(s["avg_logprob"] for s in segs) / len(segs)) if segs else float("nan")
        print(f"[win{used}] audio_lp={lp:+.3f}")
        print(f"   whisper: {r['text'][:120]!r}")
        print(f"   gt:      {gt[:120]!r}")
        used += 1


if __name__ == "__main__":
    main()
