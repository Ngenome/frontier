"""v14 eval: separate held-out samples from training samples by index."""
import torch
from datasets import load_dataset
import numpy as np
from train_dmel_lm_v14 import DMelLM_v14
from dmel import DMel, DMelConfig


def main():
    device = "cuda"
    ck = torch.load("checkpoints/dmel_lm_v14/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dim = cfg["dim"]; n_layers = cfg["n_layers"]; n_heads = cfg["n_heads"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v14(dim=dim, n_layers=n_layers, n_heads=n_heads,
                        max_seq=cfg["audio_frames"],
                        patch_size=cfg["patch_size"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"v14 params: {p:.1f}M")

    # Held out = clips AFTER the first 1024 used in training (skip 1024+)
    dmel = DMel(dmel_cfg, device=device)
    samples_per_window = cfg["audio_frames"] * dmel_cfg.hop_length
    n_eval = 32

    print(f"streaming LRS3, skipping first 1024 (training set)...", flush=True)
    ds = load_dataset("mattymchen/lrs3-test", split="train", streaming=True)
    correct = {1: 0, 5: 0, 10: 0}
    total = 0
    n = 0
    with torch.no_grad():
        for i, ex in enumerate(ds):
            if i < 1024:
                continue
            if n >= n_eval:
                break
            arr = np.asarray(ex["audio"], dtype=np.float32) / 32768.0
            vid = np.asarray(ex["video"], dtype=np.uint8)
            if arr.shape[0] < samples_per_window or vid.shape[0] < 64:
                continue
            wav = torch.from_numpy(arr[:samples_per_window]).to(device)
            codes = dmel.encode(wav)[0][:cfg["audio_frames"]]
            if codes.size(0) < cfg["audio_frames"]:
                continue
            video = torch.from_numpy(vid[:64]).to(device)
            logits = model(codes.unsqueeze(0), video.unsqueeze(0))
            pred = logits[0, :-1]
            tgt = codes[1:]
            for k in correct:
                topk = pred.topk(k, dim=-1).indices
                correct[k] += int((topk == tgt.unsqueeze(-1)).any(-1).sum())
            total += tgt.numel()
            n += 1
    print(f"v14 held-out (n={n}):")
    for k in correct:
        acc = correct[k] / total
        print(f"  top-{k}: {acc*100:.2f}%  ({acc / (1/80):.1f}x uniform)")
    print(f"v11 ref (audio-only, 47h, no video): top-1 41.09, top-5 90.84, top-10 98.06")


if __name__ == "__main__":
    main()
