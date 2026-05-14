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

import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dmel_lm import FrameEmbedding
from flow_head import FlowHead

QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"


class DMelLM_v20(nn.Module):
    """Unified text + dual-audio model with a Qwen2.5-0.5B backbone.

    New (trainable in stage 1): two FrameEmbeddings (dMel audio in), two
    role vectors, a FlowHead (audio out). Reused from Qwen: the token
    embedding (text in) and lm_head (text out) — that's the connection to
    Qwen's language knowledge.
    """

    def __init__(self, qwen_id: str = QWEN_ID, n_channels: int = 80,
                 n_bins: int = 80, text_pad_id: int = 0):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.qwen = AutoModelForCausalLM.from_pretrained(
            qwen_id, torch_dtype=torch.bfloat16)
        dim = self.qwen.config.hidden_size  # 896 for Qwen2.5-0.5B
        self.dim = dim
        self.n_channels = n_channels
        self.n_bins = n_bins
        self.text_pad_id = text_pad_id

        # New audio-input pathways — must learn to land in Qwen's emb space.
        self.frame_emb_user = FrameEmbedding(n_channels, n_bins, dim)
        self.frame_emb_asst = FrameEmbedding(n_channels, n_bins, dim)
        self.role_user = nn.Parameter(torch.randn(dim) * 0.02)
        self.role_asst = nn.Parameter(torch.randn(dim) * 0.02)
        # New audio-output head (TML-faithful continuous mel).
        self.flow_head = FlowHead(dim, n_mels=n_channels)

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
        x = (text_emb
             + self.frame_emb_user(user_codes) + self.role_user
             + self.frame_emb_asst(asst_codes) + self.role_asst)
        out = self.qwen.model(inputs_embeds=x, past_key_values=past_key_values,
                              use_cache=use_cache)
        return out.last_hidden_state, out.past_key_values

    def losses(self, user_codes, asst_codes, asst_cont, asst_text, text_w=0.5):
        """asst_cont: [B,T,n_channels] continuous mel in [0,1] (flow target).
        Predicts assistant audio + text at t+1 from context up to t."""
        h, _ = self.hidden(user_codes, asst_codes, asst_text)
        h_pred = h[:, :-1, :]
        # Audio: conditional-OT flow loss predicting the next mel frame.
        flow_loss = self.flow_head.flow_loss(asst_cont[:, 1:, :], h_pred)
        # Text: Qwen's own lm_head predicting the next BPE token; PAD frames
        # (assistant not speaking) are ignored.
        t_logits = self.qwen.lm_head(h_pred)
        text_loss = F.cross_entropy(
            t_logits.reshape(-1, t_logits.size(-1)).float(),
            asst_text[:, 1:].reshape(-1),
            ignore_index=self.text_pad_id,
        )
        return flow_loss + text_w * text_loss, flow_loss, text_loss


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
    smoke_test(sys.argv[1] if len(sys.argv) > 1 else "cuda")
