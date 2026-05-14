"""v16 eval: does the dual-stream model learn turn-taking + content?

Final loss 0.48 looks great but the assistant stream is ~50% silence —
a model that just predicts silence well scores low loss. So we split
evaluation by whether the GROUND-TRUTH assistant frame is silence-like
or speech-like:

  - "B-silent" frames: assistant should be quiet. Easy to predict.
  - "B-speech" frames: assistant is talking. The real test.

We also measure TURN-TAKING: treat each frame as a binary
speech/silence decision for the assistant. Does the model's prediction
(argmax codes → mean energy) match whether B is actually speaking?

Held-out: dialogue_iterator with seed-0 shuffle is deterministic;
trainer used the first 4096 windows, so we eval on windows 4096+.
"""
import sys
import torch
from train_dmel_lm_v16 import DMelLM_v15
from data_dialogue import dialogue_iterator
from dmel import DMelConfig


SILENCE_THRESH = 25.0  # mean dMel code below this ≈ silence


def main():
    device = "cuda"
    ck = torch.load("checkpoints/dmel_lm_v16/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v15(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"v16 params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    # Skip the first n_buffer windows (training set), eval on the rest
    n_train = cfg["n_buffer"]
    it = dialogue_iterator(window_frames=cfg["window"], device=device, dmel_cfg=dmel_cfg)

    # Per-category accuracy
    sil_correct = {1: 0, 5: 0}
    sil_total = 0
    sp_correct = {1: 0, 5: 0}
    sp_total = 0
    # Turn-taking confusion: predicted-speech vs actual-speech
    tt = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    n_windows = 0

    with torch.no_grad():
        for i, (a, b) in enumerate(it):
            if i < n_train:
                continue
            if n_windows >= 64:
                break
            n_windows += 1
            logits = model(a.unsqueeze(0), b.unsqueeze(0))  # [1,T,C,V]
            pred = logits[0, :-1]  # predict frame t+1 from t
            tgt = b[1:]            # [T-1, C]
            # Per-frame: is the GT assistant frame silence or speech?
            frame_energy = tgt.float().mean(dim=-1)  # [T-1]
            is_speech = frame_energy > SILENCE_THRESH

            top1 = pred.topk(1, dim=-1).indices  # [T-1, C, 1]
            top5 = pred.topk(5, dim=-1).indices
            match1 = (top1 == tgt.unsqueeze(-1)).any(-1)  # [T-1, C]
            match5 = (top5 == tgt.unsqueeze(-1)).any(-1)

            # Split accuracy by speech/silence
            sp_mask = is_speech.unsqueeze(-1).expand_as(match1)
            sil_mask = ~sp_mask
            sp_correct[1] += int(match1[sp_mask].sum())
            sp_correct[5] += int(match5[sp_mask].sum())
            sp_total += int(sp_mask.sum())
            sil_correct[1] += int(match1[sil_mask].sum())
            sil_correct[5] += int(match5[sil_mask].sum())
            sil_total += int(sil_mask.sum())

            # Turn-taking: predicted frame energy from argmax codes
            pred_codes = pred.argmax(dim=-1)  # [T-1, C]
            pred_energy = pred_codes.float().mean(dim=-1)
            pred_speech = pred_energy > SILENCE_THRESH
            tt["tp"] += int((pred_speech & is_speech).sum())
            tt["tn"] += int((~pred_speech & ~is_speech).sum())
            tt["fp"] += int((pred_speech & ~is_speech).sum())
            tt["fn"] += int((~pred_speech & is_speech).sum())

    print(f"\nv16 held-out eval ({n_windows} windows beyond training set):", flush=True)
    print(f"  B-SILENT frames ({sil_total}):", flush=True)
    if sil_total:
        print(f"    top-1 {sil_correct[1]/sil_total*100:.1f}%  "
              f"top-5 {sil_correct[5]/sil_total*100:.1f}%", flush=True)
    print(f"  B-SPEECH frames ({sp_total}):", flush=True)
    if sp_total:
        print(f"    top-1 {sp_correct[1]/sp_total*100:.1f}%  "
              f"top-5 {sp_correct[5]/sp_total*100:.1f}%", flush=True)
    # Turn-taking
    tot = sum(tt.values())
    if tot:
        acc = (tt["tp"] + tt["tn"]) / tot
        prec = tt["tp"] / max(1, tt["tp"] + tt["fp"])
        rec = tt["tp"] / max(1, tt["tp"] + tt["fn"])
        print(f"  TURN-TAKING (predict assistant speaks-or-silent):", flush=True)
        print(f"    accuracy {acc*100:.1f}%  precision {prec*100:.1f}%  "
              f"recall {rec*100:.1f}%", flush=True)
        print(f"    confusion: tp={tt['tp']} tn={tt['tn']} fp={tt['fp']} fn={tt['fn']}",
              flush=True)
        # baseline: always-predict-silence accuracy
        always_sil = (tt["tn"] + tt["fp"]) / tot
        print(f"    baseline (always-silent) accuracy: {always_sil*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
