"""v13 held-out eval (text+audio model)."""
import torch
from train_dmel_lm_v4 import DMelLM_v4
from data_libritts_aligned import aligned_text_audio_iterator
from data_libritts import LibriTTSConfig
from dmel import DMelConfig
import text_tokenizer as ttk


def main():
    ck = torch.load("checkpoints/dmel_lm_v13/ckpt.pt", map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    dim, n_layers, n_heads, win = cfg["dim"], cfg["n_layers"], cfg["n_heads"], cfg["window"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v4(dim=dim, n_layers=n_layers, n_heads=n_heads, max_seq=win).cuda().bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {nparams:.1f}M  dim={dim} layers={n_layers}")
    it = aligned_text_audio_iterator(window_frames=win, device="cuda",
                                       dmel_cfg=dmel_cfg,
                                       data_cfg=LibriTTSConfig(split="test.clean"),
                                       progress_every=4)
    a_correct = {1: 0, 5: 0, 10: 0}
    t_correct = {1: 0, 5: 0, 10: 0}
    a_total = t_total = 0
    n = 0
    with torch.no_grad():
        for i, (a, t) in enumerate(it):
            if i >= 16:
                break
            n += 1
            a_logits, t_logits = model(a.unsqueeze(0), t.unsqueeze(0))
            a_pred = a_logits[0, :-1]; a_tgt = a[1:]
            for k in a_correct:
                topk = a_pred.topk(k, dim=-1).indices
                a_correct[k] += int((topk == a_tgt.unsqueeze(-1)).any(-1).sum())
            a_total += a_tgt.numel()
            t_pred = t_logits[0, :-1]; t_tgt = t[1:]
            for k in t_correct:
                topk = t_pred.topk(k, dim=-1).indices
                t_correct[k] += int((topk == t_tgt.unsqueeze(-1)).any(-1).sum())
            t_total += t_tgt.numel()
    print(f"v13 held-out (n={n} windows):")
    print("  AUDIO:")
    for k in a_correct:
        acc = a_correct[k] / a_total
        print(f"    top-{k}: {acc*100:.2f}%  ({acc / (1/80):.1f}x uniform)")
    print("  TEXT:")
    for k in t_correct:
        acc = t_correct[k] / t_total
        print(f"    top-{k}: {acc*100:.2f}%  ({acc / (1/40):.1f}x uniform)")
    print()
    print("v11 ref (no text, 65k buf): audio top-1 41.09, top-5 90.84, top-10 98.06")
    print("v7  ref (text, 4096 buf):   audio top-1 20.87, top-5 74.96, top-10 94.37")


if __name__ == "__main__":
    main()
