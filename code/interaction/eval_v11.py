"""Quick eval for v11."""
import sys
import torch
from train_dmel_lm import DMelLM
from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMelConfig


def main():
    ck = torch.load("checkpoints/dmel_lm_v11/ckpt.pt", map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    dim = cfg["dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    win = cfg["window"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM(dim=dim, n_layers=n_layers, n_heads=n_heads, max_seq=win).cuda().bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {nparams:.1f}M  dim={dim} layers={n_layers}")
    it = dmel_iterator(window_frames=win, device="cuda", dmel_cfg=dmel_cfg,
                        data_cfg=LibriTTSConfig(split="test.clean"))
    correct = {1: 0, 5: 0, 10: 0}
    total = 0
    with torch.no_grad():
        for i, codes in enumerate(it):
            if i >= 16:
                break
            logits = model(codes.unsqueeze(0))
            pred = logits[0, :-1]
            tgt = codes[1:]
            for k in correct:
                topk = pred.topk(k, dim=-1).indices
                correct[k] += int((topk == tgt.unsqueeze(-1)).any(-1).sum())
            total += tgt.numel()
    print("v11 held-out:")
    for k in correct:
        acc = correct[k] / total
        print(f"  top-{k}: {acc*100:.2f}%  ({acc / (1/80):.1f}x uniform)")
    print("v10 ref: top-1 39.36, top-5 89.64, top-10 97.93")
    print("v9  ref: top-1 37.81, top-5 88.05, top-10 97.62")


if __name__ == "__main__":
    main()
