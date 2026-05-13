"""Held-out eval for v6 — does inner monologue actually help generalization?

Computes top-k accuracy on LibriTTS test set, just like cycle 139's eval
for v3, so we can directly compare numbers.
"""
from __future__ import annotations

import sys

import torch

from dmel import DMelConfig
from data_libritts_aligned import aligned_text_audio_iterator
from train_dmel_lm_v4 import DMelLM_v4
from train_dmel_lm_v6 import TrainV6Config
import text_tokenizer as ttk
from data_libritts import LibriTTSConfig


def load_v6(ckpt_path, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainV6Config(**ckpt["cfg"])
    dmel_cfg = DMelConfig(**ckpt["dmel_cfg"])
    model = DMelLM_v4(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                      max_seq=cfg.window).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, dmel_cfg


@torch.no_grad()
def eval_held_out(model, cfg, dmel_cfg, device, n_windows=16, ks=(1, 5, 10)):
    print(f"[v6-eval] collecting {n_windows} held-out windows...", flush=True)
    data_cfg = LibriTTSConfig(split="test.clean")
    it = aligned_text_audio_iterator(window_frames=cfg.window, device=device,
                                      dmel_cfg=dmel_cfg, data_cfg=data_cfg,
                                      progress_every=4)
    a_correct = {k: 0 for k in ks}
    t_correct = {k: 0 for k in ks}
    a_total = t_total = 0
    a_loss_sum = t_loss_sum = 0.0
    n_batches = 0

    for i, (a_codes, t_codes) in enumerate(it):
        if i >= n_windows:
            break
        a_batch = a_codes.unsqueeze(0)
        t_batch = t_codes.unsqueeze(0)
        a_logits, t_logits = model(a_batch, t_batch)

        # Audio top-k
        a_pred = a_logits[0, :-1, :, :]
        a_tgt = a_codes[1:]
        for k in ks:
            tk = a_pred.topk(k, dim=-1).indices
            m = (tk == a_tgt.unsqueeze(-1)).any(dim=-1)
            a_correct[k] += int(m.sum().item())
        a_total += a_tgt.numel()

        # Text top-k
        t_pred = t_logits[0, :-1, :]
        t_tgt = t_codes[1:]
        for k in ks:
            tk = t_pred.topk(k, dim=-1).indices
            m = (tk == t_tgt.unsqueeze(-1)).any(dim=-1)
            t_correct[k] += int(m.sum().item())
        t_total += t_tgt.numel()

        # Losses
        a_loss_sum += torch.nn.functional.cross_entropy(
            a_pred.reshape(-1, a_pred.size(-1)),
            a_tgt.reshape(-1).to(device)
        ).item()
        t_loss_sum += torch.nn.functional.cross_entropy(
            t_pred.reshape(-1, t_pred.size(-1)),
            t_tgt.reshape(-1).to(device)
        ).item()
        n_batches += 1

    print(f"\n[v6-eval] === Audio (vs v3) ===", flush=True)
    for k in ks:
        acc = a_correct[k] / a_total
        print(f"  top-{k:2d}: {acc*100:6.2f}%  ({acc / (1/80):.1f}x uniform 1.25%)",
              flush=True)
    print(f"  avg audio CE on test: {a_loss_sum/n_batches:.4f}", flush=True)
    print(f"  v3 reference: top-1=23.09%, top-5=78.31%, top-10=95.78%", flush=True)

    print(f"\n[v6-eval] === Text ===", flush=True)
    for k in ks:
        acc = t_correct[k] / t_total
        print(f"  top-{k:2d}: {acc*100:6.2f}%  ({acc / (1/ttk.VOCAB_SIZE):.1f}x uniform "
              f"{100/ttk.VOCAB_SIZE:.2f}%)", flush=True)
    print(f"  avg text CE on test: {t_loss_sum/n_batches:.4f}", flush=True)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v6/ckpt.pt"
    n_windows = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    print(f"[v6-eval] device={device} ckpt={ckpt} n_windows={n_windows}",
          flush=True)
    model, cfg, dmel_cfg = load_v6(ckpt, device)
    print(f"[v6-eval] {sum(p.numel() for p in model.parameters())/1e6:.0f}M params",
          flush=True)
    eval_held_out(model, cfg, dmel_cfg, device, n_windows=n_windows)


if __name__ == "__main__":
    main()
