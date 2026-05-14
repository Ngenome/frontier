"""Honest v14 eval — replicate trainer's EXACT clip-collection logic.

The trainer (data_lrs3.lrs3_iterator + fill_buffer) collects the first
1024 clips that pass the length filter. Only ~29% of streamed clips
pass, so the trainer consumed roughly raw index 0..3500 to fill its
buffer. The cycle-165 "eval at index 1024+" was INSIDE that range —
that's why it got 100% (pure memorization of training clips).

This script:
  1. Replays the trainer's lrs3_iterator, collecting 1024 valid clips,
     hashing every one.
  2. Continues the SAME iterator past clip 1024 to collect 32 more
     valid clips — these are genuinely never-seen.
  3. Evals v14 on those.
"""
import hashlib
import numpy as np
import torch
from train_dmel_lm_v14 import DMelLM_v14
from data_lrs3 import lrs3_iterator
from dmel import DMelConfig


def codes_hash(audio_codes, video):
    h = hashlib.sha1()
    h.update(audio_codes.cpu().numpy().tobytes())
    h.update(video[:3].cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    device = "cuda"
    ck = torch.load("checkpoints/dmel_lm_v14/ckpt.pt", map_location=device,
                    weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v14(dim=cfg["dim"], n_layers=cfg["n_layers"],
                        n_heads=cfg["n_heads"], max_seq=cfg["audio_frames"],
                        patch_size=cfg["patch_size"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()

    # Single iterator instance — replicate trainer exactly.
    it = lrs3_iterator(n_audio_frames=cfg["audio_frames"], device=device,
                       dmel_cfg=dmel_cfg)

    # Phase 1: consume the first 1024 valid clips (= trainer's buffer)
    print("[honest2] consuming trainer's 1024-clip buffer...", flush=True)
    train_hashes = set()
    for i in range(cfg["n_buffer"]):  # n_buffer = 1024
        a, v = next(it)
        train_hashes.add(codes_hash(a, v))
    print(f"[honest2] {len(train_hashes)} unique training clips", flush=True)

    # Phase 2: continue the SAME iterator — these clips are post-training
    print("[honest2] collecting 32 genuinely-unseen eval clips...", flush=True)
    correct = {1: 0, 5: 0, 10: 0}
    total = 0
    n_eval = 0
    n_leak = 0
    with torch.no_grad():
        while n_eval < 32:
            try:
                a, v = next(it)
            except StopIteration:
                print("[honest2] dataset exhausted", flush=True)
                break
            if codes_hash(a, v) in train_hashes:
                n_leak += 1
                continue
            logits = model(a.unsqueeze(0), v.unsqueeze(0))
            pred = logits[0, :-1]
            tgt = a[1:]
            for k in correct:
                topk = pred.topk(k, dim=-1).indices
                correct[k] += int((topk == tgt.unsqueeze(-1)).any(-1).sum())
            total += tgt.numel()
            n_eval += 1

    print(f"\n[honest2] eval clips: {n_eval}  (leak-skipped: {n_leak})", flush=True)
    if total:
        print(f"[honest2] v14 GENUINELY held-out:", flush=True)
        for k in correct:
            acc = correct[k] / total
            print(f"  top-{k}: {acc*100:.2f}%  ({acc / (1/80):.1f}x uniform)",
                  flush=True)
        print(f"[honest2] v11 audio-only ref: top-1 41.09%", flush=True)


if __name__ == "__main__":
    main()
