"""Generate a dialogue with the unified v18 model.

v18 is the full TML stack. Given the user stream, it generates the
assistant stream — both audio (flow head, continuous mel) and text
(inner monologue) — autoregressively.

Per step t:
  h = backbone(user[:t], asst_audio[:t], asst_text[:t])
  asst_audio[t+1] = flow_head.sample(h[-1])      (continuous mel)
  asst_text[t+1]  = argmax/sample text_head(h[-1])
  re-quantize asst_audio[t+1] -> codes for next input step

Outputs: user.wav, assistant.wav (flow-decoded), mixed.wav, and the
generated assistant text (the inner monologue).
"""
import sys
import os
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np

from train_dmel_lm_v18b import DMelLM_v18b
from data_dialogue_text import dialogue_text_iterator
from dmel import DMelConfig
from flow_head import FlowHead
from hifigan_ceiling import load_hifigan
from gen_v17 import normed_to_hifigan_ln
import text_tokenizer as ttk


@torch.no_grad()
def generate(model, cfg, user_codes, n_flow_steps=8, device="cuda", text_feedback=True):
    """Autoregressive: generate assistant audio + text from user stream."""
    T, C = user_codes.shape
    W = cfg["window"]
    asst_codes = torch.zeros_like(user_codes)
    asst_text = torch.full((T,), ttk.PAD, dtype=torch.long, device=device)
    asst_cont = torch.zeros(T, C, device=device, dtype=torch.bfloat16)
    text_out = []
    for t in range(T - 1):
        lo = max(0, t + 1 - W)
        h = model.hidden(user_codes[lo:t+1].unsqueeze(0),
                         asst_codes[lo:t+1].unsqueeze(0),
                         asst_text[lo:t+1].unsqueeze(0))
        h_last = h[:, -1:, :]
        # Audio: discrete depth-head sample (v18b uses discrete head)
        a_logits = model.depth_head(h_last).view(1, 1, model.n_channels, model.n_bins)
        a_probs = F.softmax(a_logits[0, 0].float() / 0.8, dim=-1)  # [C, n_bins]
        codes = torch.multinomial(a_probs, num_samples=1).squeeze(-1)  # [C]
        asst_codes[t+1] = codes
        asst_cont[t+1] = codes.to(asst_cont.dtype) / 79.0  # for HiFi-GAN decode
        # Text: sample
        t_logits = model.text_head(h_last)[0, 0]  # [vocab]
        t_probs = F.softmax(t_logits.float() / 0.8, dim=-1)
        nxt = torch.multinomial(t_probs, num_samples=1).item()
        if text_feedback:
            asst_text[t+1] = nxt
        text_out.append(nxt)
    return asst_codes, asst_cont, asst_text, text_out


def main():
    device = "cuda"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/dmel_lm_v18b/audio"
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load("checkpoints/dmel_lm_v18b/ckpt.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    model = DMelLM_v18b(dim=cfg["dim"], n_layers=cfg["n_layers"],
                       n_heads=cfg["n_heads"], max_seq=cfg["window"]).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # Held-out window (beyond training buffer)
    n_train = cfg["n_buffer"]
    it = dialogue_text_iterator(window_frames=cfg["window"], device=device, dmel_cfg=dmel_cfg)
    user_codes = asst_gt = asst_text_gt = None
    for i, (u, a, c, txt) in enumerate(it):
        if i < n_train:
            continue
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if 0.25 < a_act < 0.75 and 0.25 < b_act < 0.75:
            user_codes, asst_gt, asst_text_gt = u, a, txt
            break
        if i > n_train + 300:
            user_codes, asst_gt, asst_text_gt = u, a, txt
            break
    if user_codes is None:
        print("[gen-v18b] no held-out window", flush=True)
        return

    print(f"[gen-v18b] generating {user_codes.shape[0]} frames "
          f"(audio via flow head + text via inner monologue)...", flush=True)
    import sys as _s
    tf = ("notext" not in _s.argv)
    asst_codes, asst_cont, asst_text, text_out = generate(
        model, cfg, user_codes, n_flow_steps=8, device=device, text_feedback=tf)
    print(f"[gen-v18b] text_feedback={tf}", flush=True)

    # Turn-taking + text
    gt_sp = asst_gt.float().mean(-1) > 25
    gen_sp = asst_codes.float().mean(-1) > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    gen_text_str = ttk.decode([t for t in text_out if t != ttk.PAD])
    print(f"[gen-v18b] turn-pattern agreement: {agree*100:.0f}%", flush=True)
    print(f"[gen-v18b] generated inner-monologue text: {gen_text_str[:120]!r}", flush=True)

    # Decode audio
    def decode_cont(cont):
        ln = normed_to_hifigan_ln(cont.float(), dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    def decode_codes(codes):
        from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel
        ln = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        with torch.no_grad():
            w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    user_wav = decode_codes(user_codes)
    asst_wav = decode_cont(asst_cont)
    m = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :m] + asst_wav[..., :m]
    torchaudio.save(os.path.join(out_dir, "user.wav"), user_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "assistant.wav"), asst_wav, 16000)
    torchaudio.save(os.path.join(out_dir, "mixed.wav"), mixed, 16000)
    print(f"[gen-v18b] saved user.wav, assistant.wav, mixed.wav in {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
