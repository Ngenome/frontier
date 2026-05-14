"""Generate audio from v17 (flow-head model) and compare to v11 (discrete).

v17 produces CONTINUOUS mel via flow matching. Generation:
  1. seed dMel codes → backbone hidden h
  2. flow_head.sample(h, n_steps) → continuous normalized mel [0,1]
  3. normalized mel → HiFi-GAN ln-mel scale → HiFi-GAN → waveform

For autoregressive continuation we need codes (discrete) to feed back as
input. We get them by re-quantizing the flow-sampled continuous mel.
This is the honest pipeline: flow head generates continuous, we
re-discretize for the next input step (the input embedding is discrete).
"""
import sys
import os
import torch
import torchaudio

from train_dmel_lm_v17 import DMelLM_v17
from data_libritts import dmel_iterator, LibriTTSConfig
from dmel import DMel, DMelConfig
from hifigan_ceiling import load_hifigan


def normed_to_hifigan_ln(normed_mel, dmel_cfg):
    """Continuous normalized mel [0,1] → HiFi-GAN ln(amplitude) scale.
    Same conversion as dmel_codes_to_hifigan_ln_mel but from continuous."""
    log_mel_db = normed_mel * (dmel_cfg.db_max - dmel_cfg.db_min) + dmel_cfg.db_min
    log_mel_ln = log_mel_db * (torch.log(torch.tensor(10.0)) / 10.0)
    return log_mel_ln.transpose(-1, -2).unsqueeze(0)  # [1, n_mels, T]


@torch.no_grad()
def generate(model, cfg, seed_codes, n_new, n_flow_steps=8, device="cuda"):
    """Autoregressive: backbone → flow sample → re-quantize → feed back."""
    dmel_cfg_local = DMelConfig.hifigan_compatible()
    out_codes = seed_codes.clone()
    out_cont = []  # collected continuous mels for the generated part
    W = cfg["window"]
    for _ in range(n_new):
        ctx = out_codes[-W + 1:].unsqueeze(0)
        h = model.hidden(ctx)  # [1, T, dim]
        # Flow-sample the next frame's continuous mel from the last hidden
        h_last = h[:, -1:, :]  # [1, 1, dim]
        mel = model.flow_head.sample(h_last, n_steps=n_flow_steps)  # [1,1,n_mels] in [0,1]
        out_cont.append(mel[0, 0])
        # Re-quantize to codes to feed back as input
        codes = (mel[0, 0] * 79).round().long().clamp(0, 79)
        out_codes = torch.cat([out_codes, codes.unsqueeze(0)], dim=0)
    return out_codes, torch.stack(out_cont, dim=0) if out_cont else None


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v17/audio"
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load("checkpoints/dmel_lm_v17/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v17(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # Seed from LibriTTS test
    it = dmel_iterator(window_frames=cfg["window"], device=device,
                       dmel_cfg=dmel_cfg, data_cfg=LibriTTSConfig(split="test.clean"))
    seed_full = next(it)
    seed = seed_full[:40]

    print(f"[gen-v17] generating 125 frames via flow head (8 ODE steps)...", flush=True)
    full_codes, gen_cont = generate(model, cfg, seed, n_new=125, n_flow_steps=8,
                                    device=device)

    # Decode the generated continuous mel directly (no re-quantization loss)
    if gen_cont is not None:
        ln_mel = normed_to_hifigan_ln(gen_cont.float(), dmel_cfg)
        with torch.no_grad():
            wav = voc.decode_batch(ln_mel.squeeze(0).float())
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        torchaudio.save(os.path.join(out_dir, "continuation_flow.wav"),
                        wav.cpu().float(), 16000)
        print(f"[gen-v17] saved continuation_flow.wav "
              f"(continuous mel from flow head, {gen_cont.shape[0]} frames)", flush=True)
        print(f"[gen-v17] generated mel range: "
              f"[{gen_cont.min():.3f}, {gen_cont.max():.3f}]  "
              f"mean {gen_cont.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
