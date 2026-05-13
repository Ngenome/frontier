"""Multi-seed Whisper eval to check if v9 vs v10 logprob difference is robust."""
import torch
import whisper
from train_dmel_lm import DMelLM
from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMelConfig
from test_dmel_lm_v3 import generate_v3, dmel_codes_to_hifigan_ln_mel
from hifigan_ceiling import load_hifigan


def main():
    import sys
    device = "cuda"
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    print(f"[multi] loading Whisper-small and HiFi-GAN...", flush=True)
    wm = whisper.load_model("small", device=device)
    voc = load_hifigan(device)
    dmel_cfg_ref = DMelConfig.hifigan_compatible()

    # Collect N distinct seeds
    print(f"[multi] collecting {n_seeds} seed clips...", flush=True)
    it = dmel_iterator(window_frames=160, device=device,
                       dmel_cfg=dmel_cfg_ref,
                       data_cfg=LibriTTSConfig(split="test.clean"))
    seeds = []
    for i, codes in enumerate(it):
        if i >= n_seeds:
            break
        seeds.append(codes[:40])

    results = {}
    for ckpt_name, ckpt_path in [
        ("v9", "checkpoints/dmel_lm_v9/ckpt.pt"),
        ("v11", "checkpoints/dmel_lm_v11/ckpt.pt"),
        ("v12", "checkpoints/dmel_lm_v12/ckpt.pt"),
    ]:
        print(f"\n[multi] === {ckpt_name} ===", flush=True)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        dmel_cfg = DMelConfig(**ck["dmel_cfg"])
        model = DMelLM(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
        model.load_state_dict(ck["model"]); model.eval()
        class C: pass
        c = C(); c.window = cfg["window"]

        logprobs = []
        for i, seed in enumerate(seeds):
            full = generate_v3(model, c, seed, n_new_frames=188,
                                temperature=0.8, greedy=False, device=device)
            gen = full[40:]
            log_mel = dmel_codes_to_hifigan_ln_mel(gen, dmel_cfg)
            with torch.no_grad():
                wav = voc.decode_batch(log_mel.squeeze(0))
            if wav.dim() == 3:
                wav = wav.squeeze(1)
            wav_np = wav.squeeze().cpu().float().numpy()
            r = wm.transcribe(wav_np, language="en", verbose=None,
                               condition_on_previous_text=False)
            txt = r["text"].strip()
            lp = sum(s.get("avg_logprob", 0) for s in r.get("segments", [])) \
                 / max(1, len(r.get("segments", [])))
            logprobs.append(lp)
            print(f"  seed {i}: lp={lp:+.3f}  text={txt!r}", flush=True)

        import statistics
        results[ckpt_name] = logprobs
        print(f"  mean={statistics.mean(logprobs):+.3f}  "
              f"median={statistics.median(logprobs):+.3f}  "
              f"stdev={statistics.stdev(logprobs):.3f}", flush=True)

        del model
        torch.cuda.empty_cache()

    print(f"\n[multi] === SUMMARY ===")
    for name, lps in results.items():
        import statistics
        print(f"  {name}: mean={statistics.mean(lps):+.3f}  "
              f"median={statistics.median(lps):+.3f}", flush=True)


if __name__ == "__main__":
    main()
