"""Diagnostic: does v5 actually use the turn-boundary frame?

Test design: given a seed of speaker A's clip, generate a continuation
under two regimes:

  (1) NO_BOUNDARY: prompt = [A_clip], generate 80 frames
  (2) WITH_BOUNDARY: prompt = [A_clip, boundary_frame], generate 80 frames

If v5 learned the turn marker, the WITH_BOUNDARY continuation should
differ MORE from A's codes than NO_BOUNDARY does. If v5 ignores the
boundary, both continuations should look similar (smoothly continuing
A's voice).

We measure "differs from A" via per-channel mean difference. Repeat
across N seeds for statistical significance.
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from dmel import DMelConfig
from data_libritts_pairs import pair_iterator, TURN_BOUNDARY_CODE
from data_libritts import dmel_iterator, LibriTTSConfig
from train_dmel_lm_v5 import TrainV5Config
from train_dmel_lm import DMelLM


def load_v5(ckpt_path: str, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainV5Config(**ckpt["cfg"])
    dmel_cfg = DMelConfig(**ckpt["dmel_cfg"])
    model = DMelLM(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                   max_seq=cfg.window).to(device).bfloat16()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, dmel_cfg


@torch.no_grad()
def generate(model, max_seq, seed_codes, n_new, temperature=0.8, greedy=False,
             device="cuda"):
    out = seed_codes.clone()
    for _ in range(n_new):
        ctx = out[-max_seq + 1:].unsqueeze(0)
        logits = model(ctx)
        last = logits[0, -1, :, :]
        if greedy:
            nxt = last.argmax(dim=-1)
        else:
            probs = F.softmax(last.float() / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out = torch.cat([out, nxt.unsqueeze(0)], dim=0)
    return out


def per_channel_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean L1 difference of per-channel means."""
    return float((a.float().mean(0) - b.float().mean(0)).abs().mean())


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dmel_lm_v5/ckpt.pt"
    n_clips = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    print(f"[v5-test] device={device}  ckpt={ckpt}  n_clips={n_clips}",
          flush=True)
    model, cfg, dmel_cfg = load_v5(ckpt, device)
    print(f"[v5-test] loaded {sum(p.numel() for p in model.parameters())/1e6:.0f}M params",
          flush=True)

    # Collect single-speaker seed clips
    print(f"[v5-test] collecting {n_clips} test seeds...", flush=True)
    it = dmel_iterator(window_frames=cfg.half_window, device=device,
                       dmel_cfg=dmel_cfg,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    seeds = []
    for i, codes in enumerate(it):
        if i >= n_clips:
            break
        seeds.append(codes)

    no_boundary_dists = []
    with_boundary_dists = []

    boundary_frame = torch.full(
        (1, dmel_cfg.n_mels), TURN_BOUNDARY_CODE,
        dtype=torch.long, device=device,
    )

    for i, seed in enumerate(seeds):
        # (1) NO_BOUNDARY: continue from A
        gen_no = generate(model, cfg.window, seed, n_new=cfg.half_window,
                          temperature=0.8, device=device)
        cont_no = gen_no[cfg.half_window:]

        # (2) WITH_BOUNDARY: continue after appending a boundary frame
        seed_with_b = torch.cat([seed, boundary_frame], dim=0)
        gen_yes = generate(model, cfg.window, seed_with_b,
                           n_new=cfg.half_window,
                           temperature=0.8, device=device)
        cont_yes = gen_yes[cfg.half_window + 1:]

        d_no = per_channel_distance(seed, cont_no)
        d_yes = per_channel_distance(seed, cont_yes)
        no_boundary_dists.append(d_no)
        with_boundary_dists.append(d_yes)

        if i < 4 or i == n_clips - 1:
            print(f"[v5-test] clip {i:2d}  "
                  f"no_boundary_dist={d_no:.3f}  "
                  f"with_boundary_dist={d_yes:.3f}  "
                  f"Δ={d_yes - d_no:+.3f}", flush=True)

    d_no_t = torch.tensor(no_boundary_dists)
    d_yes_t = torch.tensor(with_boundary_dists)

    print(f"\n[v5-test] === Aggregate (n={n_clips}) ===", flush=True)
    print(f"  no_boundary continuation distance:   mean={float(d_no_t.mean()):.4f}  "
          f"std={float(d_no_t.std()):.4f}", flush=True)
    print(f"  with_boundary continuation distance: mean={float(d_yes_t.mean()):.4f}  "
          f"std={float(d_yes_t.std()):.4f}", flush=True)
    delta = float((d_yes_t - d_no_t).mean())
    delta_std = float((d_yes_t - d_no_t).std())
    print(f"  Δ (with - no): mean={delta:+.4f}  std={delta_std:.4f}", flush=True)
    # t-statistic
    t_stat = delta / (delta_std / (len(seeds) ** 0.5) + 1e-9)
    print(f"  paired t-stat: {t_stat:+.2f} (|t| > 2 ≈ p<0.05 for n=16)", flush=True)

    print(f"\n[v5-test] === Verdict ===", flush=True)
    if abs(t_stat) > 2.0:
        if delta > 0:
            print(f"  TURN BOUNDARY WORKS: with-boundary continuation differs from", flush=True)
            print(f"  the seed MORE than no-boundary continuation (Δ={delta:+.3f}, t={t_stat:+.2f}).", flush=True)
            print(f"  The model uses the boundary marker to switch speakers.", flush=True)
        else:
            print(f"  ANOMALY: with-boundary continuation differs LESS from seed", flush=True)
            print(f"  than no-boundary. Model is doing something unexpected (Δ={delta:+.3f}).",
                  flush=True)
    else:
        print(f"  INCONCLUSIVE: |t|={abs(t_stat):.2f} < 2. The boundary marker", flush=True)
        print(f"  does not significantly alter the model's continuation behavior.", flush=True)
        print(f"  Likely it's being ignored. With more training data / more steps,", flush=True)
        print(f"  may improve.", flush=True)


if __name__ == "__main__":
    main()
