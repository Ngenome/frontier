"""Hierarchical MLP stem (Touvron 2022, arXiv:2203.09795).

Encoder-free vision: split frame into non-overlapping patches, project
each patch with a stack of Linear + GELU layers to dim. Output: per-patch
embedding vectors.

For our LRS3 inputs (96x96 grayscale, single channel):
  patch_size=32 → 9 patches/frame (3x3 grid), each patch is 32x32=1024 pixels
  patch_size=48 → 4 patches/frame (2x2 grid), each 48x48=2304 pixels
  patch_size=96 → 1 patch/frame (whole image as one)

Per the paper, hMLP uses 2-3 stages with increasing patch grouping. We
simplify: single stage, flat patch → MLP → embedding.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class HMLP(nn.Module):
    """Encoder-free visual stem.

    Input: [B, T, H, W] or [B, H, W] grayscale frames (uint8 or float 0-255)
    Output: [B, T * n_patches, dim] or [B, n_patches, dim]
    """

    def __init__(self, frame_h: int = 96, frame_w: int = 96,
                 patch_size: int = 48, in_channels: int = 1,
                 dim: int = 1024, hidden_mult: int = 2):
        super().__init__()
        assert frame_h % patch_size == 0 and frame_w % patch_size == 0
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.dim = dim
        self.n_patches_h = frame_h // patch_size
        self.n_patches_w = frame_w // patch_size
        self.n_patches = self.n_patches_h * self.n_patches_w
        patch_dim = in_channels * patch_size * patch_size
        hidden = dim * hidden_mult
        self.mlp = nn.Sequential(
            nn.Linear(patch_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: [B, T, H, W] (uint8 or float) or [B, H, W].
        Returns: [B, T, n_patches, dim] or [B, n_patches, dim].
        """
        if frames.dim() == 3:
            frames = frames.unsqueeze(1)  # [B, 1, H, W]
            squeeze_t = True
        else:
            squeeze_t = False
        # Normalize uint8 to [0, 1] and match MLP weight dtype
        target_dtype = self.mlp[0].weight.dtype
        if frames.dtype == torch.uint8:
            frames = frames.to(target_dtype) / 255.0
        else:
            frames = frames.to(target_dtype)
        # If single channel and 3D image, treat as [B, T, H, W]. Add channel dim.
        if frames.dim() == 4 and self.in_channels == 1:
            # [B, T, H, W]
            B, T, H, W = frames.shape
            # Reshape into patches
            ps = self.patch_size
            assert H == self.frame_h and W == self.frame_w
            # Unfold patches
            frames = frames.reshape(B * T, 1, H, W)
            patches = frames.unfold(2, ps, ps).unfold(3, ps, ps)  # [B*T, 1, n_h, n_w, ps, ps]
            patches = patches.contiguous().view(B * T, 1, self.n_patches, ps * ps)
            patches = patches.squeeze(1)  # [B*T, n_patches, ps*ps]
            embs = self.mlp(patches)  # [B*T, n_patches, dim]
            embs = embs.view(B, T, self.n_patches, self.dim)
            if squeeze_t:
                embs = embs.squeeze(1)
            return embs
        else:
            raise NotImplementedError(f"shape {frames.shape}, channels {self.in_channels}")


if __name__ == "__main__":
    import sys
    h = HMLP(frame_h=96, frame_w=96, patch_size=48, dim=1024)
    nparams = sum(p.numel() for p in h.parameters())
    print(f"hMLP params: {nparams/1e6:.2f}M  patches/frame: {h.n_patches}")
    # Smoke test
    x = torch.randn(2, 5, 96, 96)  # B=2, T=5 frames, 96x96
    out = h(x)
    print(f"input  shape: {tuple(x.shape)}")
    print(f"output shape: {tuple(out.shape)}")
    # B=2 single image
    x = torch.randn(2, 96, 96)
    out = h(x)
    print(f"single-image input  shape: {(2, 96, 96)}")
    print(f"single-image output shape: {tuple(out.shape)}")
