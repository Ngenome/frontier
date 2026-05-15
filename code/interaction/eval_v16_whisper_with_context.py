"""Run Whisper on both the user input AND the model's response so we can
see contextually whether what the model said makes any sense given what
was said to it. One-off analysis, not part of the regular eval loop.

Usage: python eval_v16_whisper_with_context.py <multi_audio_dir>
"""
import sys
import glob
import os

import whisper


def main():
    audio_dir = sys.argv[1] if len(sys.argv) > 1 else \
        "checkpoints/dmel_lm_v16_xxl/multi_audio"
    wh = whisper.load_model("small", device="cuda")
    user_files = sorted(glob.glob(os.path.join(audio_dir, "win*_user.wav")))
    for uf in user_files:
        gf = uf.replace("_user.wav", "_gen.wav")
        idx = os.path.basename(uf).replace("_user.wav", "")
        ur = wh.transcribe(uf, language="en", fp16=True, no_speech_threshold=0.6)
        gr = wh.transcribe(gf, language="en", fp16=True, no_speech_threshold=0.6)
        u_lp = (sum(s["avg_logprob"] for s in ur["segments"])
                / len(ur["segments"])) if ur["segments"] else float("nan")
        g_lp = (sum(s["avg_logprob"] for s in gr["segments"])
                / len(gr["segments"])) if gr["segments"] else float("nan")
        print(f"--- {idx} ---")
        print(f"  USER  (lp={u_lp:+.2f}): {ur['text'].strip()!r}")
        print(f"  MODEL (lp={g_lp:+.2f}): {gr['text'].strip()!r}")


if __name__ == "__main__":
    main()
