"""v20: the unified TML stack grafted onto a pretrained text LLM.

v19 proved the architecture trains and runs autoregressively, but its
inner-monologue text was gibberish — a from-scratch model has no language
knowledge. v20 grafts the audio modality onto Qwen2.5-0.5B-Instruct so
the text stream connects to a real language model. See BACKBONE_PLAN.md.

Architecture (per-frame):
  inputs_embeds =  qwen.embed_tokens(asst_text_bpe)      # Qwen's OWN text emb
                 + frame_emb_user(user_audio_codes) + role_user
                 + frame_emb_asst(asst_audio_codes) + role_asst
  hidden        =  qwen.model(inputs_embeds=...)          # Qwen decoder
  audio out     =  flow_head(hidden)                      # new, TML-faithful
  text out      =  qwen.lm_head(hidden)                   # Qwen's OWN head

Staged training (--stage):
  1  freeze the Qwen backbone, train only the new audio pieces
  2  unfreeze at low LR (+ text-replay, a later addition)

This file: the model class + a forward/loss SMOKE TEST. The BPE dataloader
(data_dialogue_text_bpe.py) and full training loop are separate.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dmel_lm import FrameEmbedding
from flow_head import FlowHead
from dmel import DMelConfig
from data_dialogue_text_bpe import dialogue_text_bpe_iterator, get_tokenizer

QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"


class DMelLM_v20(nn.Module):
    """Unified text + dual-audio model with a Qwen2.5-0.5B backbone.

    New (trainable in stage 1): two FrameEmbeddings (dMel audio in), two
    role vectors, a FlowHead (audio out). Reused from Qwen: the token
    embedding (text in) and lm_head (text out) — that's the connection to
    Qwen's language knowledge.
    """

    def __init__(self, qwen_id: str = QWEN_ID, n_channels: int = 80,
                 n_bins: int = 80, text_pad_id: int = 0, fusion: str = "sum",
                 audio_head: str = "flow"):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.qwen = AutoModelForCausalLM.from_pretrained(
            qwen_id, torch_dtype=torch.bfloat16)
        dim = self.qwen.config.hidden_size  # 896 for Qwen2.5-0.5B
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.text_pad_id = text_pad_id
        self.fusion = fusion
        self.audio_head = audio_head

        # New audio-input pathways — must learn to land in Qwen's emb space.
        self.frame_emb_user = FrameEmbedding(n_channels, n_bins, dim)
        self.frame_emb_asst = FrameEmbedding(n_channels, n_bins, dim)
        if fusion == "sum":
            # Plain elementwise sum; role vectors tag which audio is which.
            self.role_user = nn.Parameter(torch.randn(dim) * 0.02)
            self.role_asst = nn.Parameter(torch.randn(dim) * 0.02)
        elif fusion == "learned":
            # Learned projection of [text ; user_audio ; asst_audio] -> dim.
            # Identity-init on the text slice, ZERO on the audio slices, so
            # at init the input is exactly clean text (Qwen's pretrained
            # weights work perfectly) and audio is folded in gradually as
            # training learns — a cleaner start than text + random noise.
            # The concat-slot position also tags role, so no role vectors.
            self.fuse_proj = nn.Linear(3 * dim, dim, bias=False)
            with torch.no_grad():
                self.fuse_proj.weight.zero_()
                self.fuse_proj.weight[:, :dim] = torch.eye(dim)
        else:
            raise ValueError(f"unknown fusion: {fusion}")
        # New audio-output head. "flow" = TML-faithful continuous mel, but
        # the flow head was diagnosed (v17 & v20, cycle ~223) to produce a
        # scrubbing/non-speech texture regardless of backbone. "discrete" =
        # Moshi-style depth head — v11/v16/v19 used it and sounded
        # speech-textured.
        if audio_head == "flow":
            self.flow_head = FlowHead(dim, n_mels=n_channels)
        elif audio_head == "discrete":
            self.depth_head = nn.Linear(dim, n_channels * n_bins, bias=False)
        else:
            raise ValueError(f"unknown audio_head: {audio_head}")

    def freeze_backbone(self, frozen: bool = True):
        """Stage 1 freezes the Qwen backbone; the new audio pieces (and the
        tied lm_head, which shares weights with embed_tokens) stay trainable
        only as far as we choose. We freeze qwen.model; lm_head/embed_tokens
        are part of qwen and freeze with it."""
        for p in self.qwen.parameters():
            p.requires_grad = not frozen

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def hidden(self, user_codes, asst_codes, asst_text,
               past_key_values=None, use_cache=False):
        """user_codes/asst_codes: [B,T,n_channels] int64.
        asst_text: [B,T] Qwen BPE token ids. Returns (hidden, past)."""
        text_emb = self.qwen.get_input_embeddings()(asst_text)  # [B,T,dim]
        fu = self.frame_emb_user(user_codes)
        fa = self.frame_emb_asst(asst_codes)
        if self.fusion == "sum":
            x = text_emb + fu + self.role_user + fa + self.role_asst
        else:  # learned projection of the concatenation
            x = self.fuse_proj(torch.cat([text_emb, fu, fa], dim=-1))
        out = self.qwen.model(inputs_embeds=x, past_key_values=past_key_values,
                              use_cache=use_cache)
        return out.last_hidden_state, out.past_key_values

    def losses(self, user_codes, asst_codes, asst_cont, asst_text, text_w=0.5):
        """asst_cont: [B,T,n_channels] continuous mel in [0,1] (flow target).
        Predicts assistant audio + text at t+1 from context up to t."""
        h, _ = self.hidden(user_codes, asst_codes, asst_text)
        h_pred = h[:, :-1, :]
        # Audio loss: flow-matching velocity, or discrete per-channel CE.
        if self.audio_head == "flow":
            audio_loss = self.flow_head.flow_loss(asst_cont[:, 1:, :], h_pred)
        else:  # discrete depth head — predict next-frame dMel codes
            B, Tm1, _ = h_pred.shape
            a_logits = self.depth_head(h_pred).view(
                B, Tm1, self.n_channels, self.n_bins)
            audio_loss = F.cross_entropy(
                a_logits.reshape(-1, self.n_bins).float(),
                asst_codes[:, 1:, :].reshape(-1),
            )
        # Text: Qwen's own lm_head predicting the next BPE token; PAD frames
        # (assistant not speaking) are ignored.
        t_logits = self.qwen.lm_head(h_pred)
        text_loss = F.cross_entropy(
            t_logits.reshape(-1, t_logits.size(-1)).float(),
            asst_text[:, 1:].reshape(-1),
            ignore_index=self.text_pad_id,
        )
        return audio_loss + text_w * text_loss, audio_loss, text_loss


@dataclass
class TrainV20Config:
    window: int = 200
    batch_size: int = 16
    n_buffer: int = 90000          # > corpus -> loads it all (like v19)
    n_steps: int = 20000
    lr: float = 3e-4               # stage 1: training fresh small modules
    lr_stage2: float = 2e-5        # stage 2: gentle, backbone is pretrained
    warmup_steps: int = 1200
    weight_decay: float = 0.1
    text_loss_weight: float = 0.5
    log_every: int = 400
    data_dir: str = "data/synth_dialogue"
    ckpt_dir: str = "checkpoints/dmel_lm_v20"


def fill_buffer(cfg, dmel_cfg, device):
    print(f"[v20] filling BPE buffer up to {cfg.n_buffer} windows...", flush=True)
    t0 = time.time()
    it = dialogue_text_bpe_iterator(data_dir=cfg.data_dir,
                                    window_frames=cfg.window, device=device,
                                    dmel_cfg=dmel_cfg)
    ua, aa, ac, at = [], [], [], []
    for u, a, c, t in it:
        ua.append(u.cpu()); aa.append(a.cpu())
        ac.append(c.cpu()); at.append(t.cpu())
        if len(ua) >= cfg.n_buffer:
            break
        if len(ua) % 4096 == 0:
            print(f"[v20]   {len(ua)} windows ({time.time()-t0:.0f}s)", flush=True)
    ua = torch.stack(ua); aa = torch.stack(aa)
    ac = torch.stack(ac); at = torch.stack(at)
    print(f"[v20] buffer: {tuple(ua.shape)} in {time.time()-t0:.0f}s", flush=True)
    return ua, aa, ac, at


def main():
    device = "cuda"
    stage = 1
    fusion = "sum"
    audio_head = "flow"
    for a in sys.argv[1:]:
        if a.startswith("stage="):
            stage = int(a.split("=")[1])
        elif a.startswith("fusion="):
            fusion = a.split("=")[1]
        elif a.startswith("audio_head="):
            audio_head = a.split("=")[1]
    cfg = TrainV20Config()
    # Each config variant gets its own checkpoint dir. Legacy names kept:
    # sum+flow -> dmel_lm_v20, learned+flow -> dmel_lm_v20_learned.
    suffix = ""
    if fusion == "learned":
        suffix += "_learned"
    if audio_head == "discrete":
        suffix += "_discrete"
    cfg.ckpt_dir = "checkpoints/dmel_lm_v20" + suffix
    dmel_cfg = DMelConfig.hifigan_compatible()
    _, pad_id = get_tokenizer()
    print(f"[v20] stage={stage}  fusion={fusion}  audio_head={audio_head}  "
          f"pad_id={pad_id}  cfg={cfg}", flush=True)
    torch.manual_seed(0)

    ua, aa, ac, at = fill_buffer(cfg, dmel_cfg, device)
    n_buffer = ua.size(0)

    model = DMelLM_v20(text_pad_id=pad_id, fusion=fusion,
                       audio_head=audio_head).to(device).bfloat16()
    if stage == 1:
        model.freeze_backbone(True)
        lr = cfg.lr
    else:
        # stage 2: unfreeze the Qwen backbone, train gently. Text-replay
        # (Moshi's anti-forgetting trick) is a TODO refinement.
        model.freeze_backbone(False)
        ck = os.path.join(cfg.ckpt_dir, "ckpt_stage1.pt")
        if os.path.exists(ck):
            model.load_state_dict(torch.load(ck, map_location=device)["model"])
            print(f"[v20] stage 2: resumed from {ck}", flush=True)
        lr = cfg.lr_stage2
    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[v20] {n_total/1e6:.1f}M total, {n_train/1e6:.1f}M trainable "
          f"({100*n_train/n_total:.1f}%), lr={lr:.1e}", flush=True)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr,
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return lr * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.n_steps - cfg.warmup_steps)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, f"ckpt_stage{stage}.pt")
    CKPT_EVERY = 2000  # periodic atomic checkpoint — a crash/reboot loses
                       # at most ~this many steps, not the whole run

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                    "dmel_cfg": asdict(dmel_cfg), "log": log, "stage": stage,
                    "text_pad_id": pad_id, "fusion": fusion,
                    "audio_head": audio_head}, tmp)
        os.replace(tmp, ckpt_path)  # atomic — mid-write crash can't corrupt it

    log = {"steps": [], "flow_loss": [], "text_loss": [], "lr": []}
    t_start = time.time()
    step_t = time.time()
    fl, tl = [], []

    for step in range(cfg.n_steps):
        idx = torch.randint(0, n_buffer, (cfg.batch_size,))
        u = ua[idx].to(device, non_blocking=True)
        a = aa[idx].to(device, non_blocking=True)
        c = ac[idx].to(device, non_blocking=True).to(torch.bfloat16)
        t = at[idx].to(device, non_blocking=True)
        cur_lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        loss, flow_loss, text_loss = model.losses(u, a, c, t, cfg.text_loss_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        fl.append(flow_loss.item()); tl.append(text_loss.item())
        if (step + 1) % cfg.log_every == 0:
            avg_f = sum(fl) / len(fl); avg_t = sum(tl) / len(tl)
            dt = time.time() - step_t
            log["steps"].append(step + 1); log["flow_loss"].append(avg_f)
            log["text_loss"].append(avg_t); log["lr"].append(cur_lr)
            print(f"[v20] step {step+1:5d}/{cfg.n_steps}  audio={avg_f:.4f}  "
                  f"text={avg_t:.4f}  lr={cur_lr:.2e}  "
                  f"{cfg.log_every/dt:.1f} steps/s", flush=True)
            fl, tl = [], []
            step_t = time.time()
        if (step + 1) % CKPT_EVERY == 0:
            _save_ckpt()
            print(f"[v20] checkpoint saved at step {step+1}", flush=True)

    total_t = time.time() - t_start
    print(f"\n[v20] stage {stage} DONE in {total_t/60:.1f} min  "
          f"final audio={log['flow_loss'][-1]:.4f} text={log['text_loss'][-1]:.4f}",
          flush=True)
    _save_ckpt()
    print(f"[v20] saved {ckpt_path}", flush=True)
    with open(os.path.join(cfg.ckpt_dir, f"log_stage{stage}.json"), "w") as f:
        json.dump(log, f, indent=2)


def smoke_test(device: str = "cuda"):
    """Build validation: load Qwen, wire the graft, run ONE forward+loss
    pass with random inputs. NOT a training run — just verifies the
    architecture composes and shapes line up."""
    print(f"[v20-smoke] loading {QWEN_ID} + grafting audio modality...",
          flush=True)
    t0 = time.time()
    model = DMelLM_v20().to(device).bfloat16()
    n_total = sum(p.numel() for p in model.parameters())
    n_new = sum(p.numel() for n, p in model.named_parameters()
                if not n.startswith("qwen."))
    print(f"[v20-smoke] loaded in {time.time()-t0:.0f}s  "
          f"total={n_total/1e6:.1f}M  new(non-qwen)={n_new/1e6:.1f}M  "
          f"dim={model.dim}", flush=True)

    model.freeze_backbone(True)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"[v20-smoke] stage-1 freeze: {n_train/1e6:.1f}M trainable "
          f"({100*n_train/n_total:.1f}%)", flush=True)

    B, T, C = 2, 32, model.n_channels
    vocab = model.qwen.config.vocab_size
    user_codes = torch.randint(0, model.n_bins, (B, T, C), device=device)
    asst_codes = torch.randint(0, model.n_bins, (B, T, C), device=device)
    asst_cont = torch.rand(B, T, C, device=device, dtype=torch.bfloat16)
    asst_text = torch.randint(0, vocab, (B, T), device=device)

    loss, flow_loss, text_loss = model.losses(
        user_codes, asst_codes, asst_cont, asst_text)
    print(f"[v20-smoke] forward+loss OK  total={loss.item():.4f}  "
          f"flow={flow_loss.item():.4f}  text={text_loss.item():.4f}",
          flush=True)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in model.trainable_parameters()
            if p.grad is not None)
    print(f"[v20-smoke] backward OK  grad flows to new pieces (sum|g|={g:.1f})",
          flush=True)
    print("[v20-smoke] PASS — the graft composes end-to-end", flush=True)


if __name__ == "__main__":
    # `python train_dmel_lm_v20.py smoke`  -> build-validation only
    # `python train_dmel_lm_v20.py stage=1` -> train stage 1 (freeze backbone)
    # `python train_dmel_lm_v20.py stage=2` -> train stage 2 (unfreeze, low LR)
    if "smoke" in sys.argv:
        smoke_test("cuda")
    else:
        main()
