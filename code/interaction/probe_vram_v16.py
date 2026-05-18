"""Quick VRAM probe for v16 training — find the max stable batch size on
the L40S without doing the slow buffer fill. Builds model + optimizer,
runs one forward + backward pass with a fake batch, records peak VRAM.

Usage:
  python probe_vram_v16.py             # sweep default batch sizes
  python probe_vram_v16.py 64,128,192  # explicit sweep
"""
import os
import sys
import torch
import gc

from train_dmel_lm_v16 import DMelLM_v15, TrainV16Config, loss_fn
from dmel import DMelConfig


def probe(batch_size: int, cfg, dmel_cfg, device, init_ckpt=None) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = DMelLM_v15(dim=cfg.dim, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                       max_seq=cfg.window).to(device).bfloat16()
    if init_ckpt:
        ck = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    # Fake batch of correct shape/dtype — codes are int64 indices in [0,80)
    a = torch.randint(0, 80, (batch_size, cfg.window, 80),
                      device=device, dtype=torch.long)
    b = torch.randint(0, 80, (batch_size, cfg.window, 80),
                      device=device, dtype=torch.long)

    try:
        logits = model(a, b)
        loss = loss_fn(logits, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        peak_b = torch.cuda.max_memory_allocated(device)
        peak_gb = peak_b / (1024 ** 3)
        result = {"batch_size": batch_size, "ok": True,
                  "peak_vram_gb": round(peak_gb, 2),
                  "loss": float(loss.item())}
    except torch.cuda.OutOfMemoryError as e:
        result = {"batch_size": batch_size, "ok": False, "err": "OOM",
                  "msg": str(e)[:200]}
    except Exception as e:
        result = {"batch_size": batch_size, "ok": False,
                  "err": type(e).__name__, "msg": str(e)[:200]}

    del model, opt
    if 'a' in dir(): del a
    if 'b' in dir(): del b
    if 'logits' in dir(): del logits
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    if len(sys.argv) > 1 and "," in sys.argv[1]:
        sizes = [int(x) for x in sys.argv[1].split(",")]
    else:
        sizes = [64, 128, 192, 256, 320, 384, 512]

    init_ckpt = os.environ.get("FRONTIER_INIT_CKPT") or None
    cfg = TrainV16Config()
    if v := os.environ.get("FRONTIER_N_LAYERS"):
        cfg.n_layers = int(v)
    if v := os.environ.get("FRONTIER_DIM"):
        cfg.dim = int(v)
    dmel_cfg = DMelConfig.hifigan_compatible()
    device = "cuda"
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    print(f"[probe] GPU: {torch.cuda.get_device_name(device)} ({total_gb:.1f} GB)")
    print(f"[probe] cfg: dim={cfg.dim} layers={cfg.n_layers} window={cfg.window}")
    print(f"[probe] init_ckpt={init_ckpt or 'none (random init)'}")
    print()

    results = []
    for bs in sizes:
        r = probe(bs, cfg, dmel_cfg, device, init_ckpt)
        results.append(r)
        if r["ok"]:
            headroom = total_gb - r["peak_vram_gb"]
            print(f"  batch={bs:4d}  ok  peak={r['peak_vram_gb']:5.2f} GB  "
                  f"headroom={headroom:5.2f} GB  loss={r['loss']:.3f}")
        else:
            print(f"  batch={bs:4d}  FAIL  {r['err']}: {r['msg'][:60]}")
            # Don't try bigger after an OOM
            if r["err"] == "OOM":
                break

    # Pick max-stable with 5GB safety buffer
    safe = [r for r in results if r["ok"]
            and (total_gb - r["peak_vram_gb"]) >= 5.0]
    if safe:
        best = max(safe, key=lambda r: r["batch_size"])
        print(f"\n[probe] max-stable with >=5GB headroom: "
              f"batch={best['batch_size']}  peak={best['peak_vram_gb']:.2f} GB")
    else:
        print("\n[probe] no batch size left >=5GB headroom — pick a smaller one")


if __name__ == "__main__":
    main()
