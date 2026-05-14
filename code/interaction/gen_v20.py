"""Generate + evaluate the v20 model (audio grafted onto Qwen2.5-0.5B).

The v20 success criterion (BACKBONE_PLAN.md): the inner-monologue text,
decoded with Qwen's tokenizer, should produce REAL ENGLISH WORDS on
held-out dialogue — not v19's char-level gibberish ("yo' do . wh") —
while turn-taking holds at or above v19's ~78%.

Autoregressive, per step t:
  h        = qwen_backbone(user[:t], asst_audio[:t], asst_text[:t])
  audio    = flow_head.sample(h[-1])  -> continuous mel -> re-quantized
  text     = qwen.lm_head(h[-1])      -> Qwen BPE token (real vocabulary)

Held-out data is the DailyDialog validation-split dir (never trained on).

Usage:
  python gen_v20.py [stage] [out_dir] [notext] [heldout_dir]
"""
import os
import sys

import torch
import torch.nn.functional as F
import torchaudio

from train_dmel_lm_v20 import DMelLM_v20
from data_dialogue_text_bpe import dialogue_text_bpe_iterator, get_tokenizer
from dmel import DMelConfig
from hifigan_ceiling import load_hifigan
from gen_v17 import normed_to_hifigan_ln
from test_dmel_lm_v3 import dmel_codes_to_hifigan_ln_mel


@torch.no_grad()
def generate(model, window, user_codes, pad_id, device="cuda",
             n_flow_steps=8, text_feedback=True):
    """Autoregressive generation of the assistant audio + text streams."""
    T, C = user_codes.shape
    asst_codes = torch.zeros_like(user_codes)
    asst_text = torch.full((T,), pad_id, dtype=torch.long, device=device)
    asst_cont = torch.zeros(T, C, device=device, dtype=torch.bfloat16)
    text_out = []
    for t in range(T - 1):
        lo = max(0, t + 1 - window)
        h, _ = model.hidden(user_codes[lo:t+1].unsqueeze(0),
                            asst_codes[lo:t+1].unsqueeze(0),
                            asst_text[lo:t+1].unsqueeze(0))
        h_last = h[:, -1:, :]
        # Audio: flow head -> continuous mel re-quantized to codes; OR
        # discrete depth head -> sample codes directly.
        if model.audio_head == "flow":
            mel = model.flow_head.sample(h_last, n_steps=n_flow_steps)  # [1,1,C]
            asst_cont[t+1] = mel[0, 0]
            asst_codes[t+1] = (mel[0, 0].float() * 79).round().long().clamp(0, 79)
        else:  # discrete depth head
            a_logits = model.depth_head(h_last).view(1, 1, C, model.n_bins)
            a_probs = F.softmax(a_logits[0, 0].float() / 0.8, dim=-1)
            codes = torch.multinomial(a_probs, num_samples=1).squeeze(-1)  # [C]
            asst_codes[t+1] = codes
            asst_cont[t+1] = codes.to(asst_cont.dtype) / 79.0
        # Text: Qwen's own lm_head -> a real BPE token.
        t_logits = model.qwen.lm_head(h_last)[0, 0].float()
        nxt = torch.multinomial(F.softmax(t_logits / 0.8, dim=-1), 1).item()
        if text_feedback:
            asst_text[t+1] = nxt
        text_out.append(nxt)
    return asst_codes, asst_cont, asst_text, text_out


def main():
    device = "cuda"
    stage = 1
    fusion = "sum"
    audio_head = "flow"
    out_dir = None
    heldout_dir = "data/synth_dialogue_heldout"
    for a in sys.argv[1:]:
        if a.isdigit():
            stage = int(a)
        elif a in ("sum", "learned"):
            fusion = a
        elif a in ("flow", "discrete"):
            audio_head = a
        elif a == "notext":
            pass
        elif os.path.isdir(a):
            heldout_dir = a
        else:
            out_dir = a
    text_feedback = "notext" not in sys.argv
    # ckpt-dir suffix scheme must match train_dmel_lm_v20.main()
    suffix = ("_learned" if fusion == "learned" else "") + \
             ("_discrete" if audio_head == "discrete" else "")
    ckpt_dir = "checkpoints/dmel_lm_v20" + suffix
    out_dir = out_dir or f"{ckpt_dir}/audio_stage{stage}"
    os.makedirs(out_dir, exist_ok=True)

    ckpt = f"{ckpt_dir}/ckpt_stage{stage}.pt"
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    window = cfg["window"]
    fusion = ck.get("fusion", "sum")
    audio_head = ck.get("audio_head", "flow")
    dmel_cfg = DMelConfig(**ck["dmel_cfg"])
    pad_id = ck["text_pad_id"]
    tok, _ = get_tokenizer()

    model = DMelLM_v20(text_pad_id=pad_id, fusion=fusion,
                       audio_head=audio_head).to(device).bfloat16()
    model.load_state_dict(ck["model"])
    model.eval()
    voc = load_hifigan(device)

    # Held-out window from the validation-split dir (never trained on).
    it = dialogue_text_bpe_iterator(data_dir=heldout_dir, window_frames=window,
                                    device=device, dmel_cfg=dmel_cfg)
    user_codes = asst_gt = None
    for i, (u, a, c, txt) in enumerate(it):
        a_act = (u.float().mean(-1) > 25).float().mean().item()
        b_act = (a.float().mean(-1) > 25).float().mean().item()
        if (0.25 < a_act < 0.75 and 0.25 < b_act < 0.75) or i > 300:
            user_codes, asst_gt = u, a
            break
    if user_codes is None:
        print(f"[gen-v20] no held-out window in {heldout_dir}", flush=True)
        return

    print(f"[gen-v20] stage {stage}, generating {user_codes.shape[0]} frames  "
          f"text_feedback={text_feedback}", flush=True)
    asst_codes, asst_cont, asst_text, text_out = generate(
        model, window, user_codes, pad_id, device=device,
        text_feedback=text_feedback)

    gt_sp = asst_gt.float().mean(-1) > 25
    gen_sp = asst_codes.float().mean(-1) > 25
    agree = (gt_sp == gen_sp).float().mean().item()
    real = [t for t in text_out if t != pad_id]
    gen_text = tok.decode(real) if real else "(none)"
    print(f"[gen-v20] turn-pattern agreement: {agree*100:.0f}%", flush=True)
    print(f"[gen-v20] generated inner-monologue text (Qwen BPE -> words):",
          flush=True)
    print(f"          {gen_text[:200]!r}", flush=True)

    def decode_cont(cont):
        ln = normed_to_hifigan_ln(cont.float(), dmel_cfg)
        w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    def decode_codes(codes):
        ln = dmel_codes_to_hifigan_ln_mel(codes, dmel_cfg)
        w = voc.decode_batch(ln.squeeze(0).float())
        return (w.squeeze(1) if w.dim() == 3 else w).cpu().float()

    user_wav = decode_codes(user_codes)
    asst_wav = decode_cont(asst_cont)
    m = min(user_wav.shape[-1], asst_wav.shape[-1])
    mixed = user_wav[..., :m] + asst_wav[..., :m]
    tag = "" if text_feedback else "_notext"
    torchaudio.save(os.path.join(out_dir, f"mixed{tag}.wav"), mixed, 16000)
    torchaudio.save(os.path.join(out_dir, f"assistant{tag}.wav"), asst_wav, 16000)
    print(f"[gen-v20] saved mixed/assistant{tag}.wav in {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
