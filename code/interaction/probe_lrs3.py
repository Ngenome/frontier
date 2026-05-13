"""Probe LRS3 dataset format on HF to verify usability for v11."""
from datasets import load_dataset
import numpy as np


def main():
    ds = load_dataset("mattymchen/lrs3-test", split="train", streaming=True)
    ex = next(iter(ds))

    video = ex["video"]
    print(f"video: {len(video)} frames")
    f0 = video[0]
    print(f"frame 0 outer len: {len(f0)}")
    if isinstance(f0[0], list):
        print(f"  row 0 len: {len(f0[0])}")
        if isinstance(f0[0][0], list):
            print(f"  pixel 0 of row 0: {f0[0][0]}")
        else:
            print(f"  pixel 0 of row 0: {f0[0][0]} (single = grayscale)")

    arr = np.array(video)
    print(f"video as ndarray: shape={arr.shape} dtype={arr.dtype}")
    print(f"  min/max: {arr.min()}/{arr.max()}")

    audio = np.array(ex["audio"])
    print(f"audio: shape={audio.shape} dtype={audio.dtype} "
          f"min/max={audio.min()}/{audio.max()}")

    print()
    print(f"inferred: audio at 16k Hz = {len(audio)/16000:.2f}s")
    print(f"inferred video FPS: {len(video) / (len(audio)/16000):.1f}")

    print()
    # Look at a few more examples for variation
    print("--- examples 1-4 shapes ---")
    it = iter(load_dataset("mattymchen/lrs3-test", split="train", streaming=True))
    for i in range(4):
        e = next(it)
        a = np.array(e["audio"])
        v = np.array(e["video"])
        print(f"[{i}] audio shape={a.shape} ({len(a)/16000:.2f}s)  "
              f"video shape={v.shape}  label={e['label'][:60]!r}")


if __name__ == "__main__":
    main()
