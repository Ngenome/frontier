"""Run Whisper on the ground-truth track_b of each heldout clip,
compare to the gt transcript. Establishes the ceiling for w<>g CER.
"""
import ast, glob, os, sys
import numpy as np
import torch, torchaudio, whisper

HELDOUT = "data/synth_dialogue_heldout"


def gt_assistant_text(d, max_sec):
    timing = ast.literal_eval(str(d["timing"].item()))
    transcript = str(d["transcript"].item())
    lines = transcript.split("\n")
    out = []
    for i, seg in enumerate(timing):
        if seg["speaker"] != "B" or i >= len(lines): continue
        if seg["start"] < max_sec:
            out.append(lines[i].strip())
    return " ".join(out)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    device = "cuda"
    wh = whisper.load_model("small", device=device)
    files = sorted(glob.glob(f"{HELDOUT}/dialogue_*.npz"))
    np.random.default_rng(7).shuffle(files)
    used = 0
    for f in files:
        if used >= n: break
        d = np.load(f, allow_pickle=True)
        tb = d["track_b"]
        if tb.dtype == np.int16:
            tb = tb.astype(np.float32) / 32767.0
        # Original is 24kHz; need to resample to 16kHz for Whisper.
        wav = torch.from_numpy(tb.astype(np.float32))
        # First 12 seconds at 24kHz = 288000 samples
        wav = wav[:288000]
        wav = torchaudio.functional.resample(wav, 24000, 16000)
        tmp = f"/tmp/_gt_tb_{used}.wav"
        torchaudio.save(tmp, wav.unsqueeze(0), 16000)
        r = wh.transcribe(tmp, language="en", fp16=True, no_speech_threshold=0.6)
        gt = gt_assistant_text(d, 12.0)
        print(f"[win{used}] audio_lp={(sum(s['avg_logprob'] for s in r['segments'])/len(r['segments']) if r['segments'] else float('nan')):+.3f}")
        print(f"   whisper: {r['text'][:120]!r}")
        print(f"   gt:      {gt[:120]!r}")
        used += 1


if __name__ == "__main__":
    main()
