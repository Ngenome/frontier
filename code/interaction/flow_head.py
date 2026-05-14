"""Conditional flow-matching head for continuous mel-vector output.

TML uses a flow head (Lipman et al. 2022) for audio output instead of
discrete codes. This module implements conditional optimal-transport
flow matching:

Training:
  x_1 = target continuous mel vector  [B, T, n_mels]   (in [0,1])
  x_0 ~ N(0, I)                        same shape
  t   ~ U(0, 1)                        [B, T, 1]
  x_t = (1 - t) * x_0 + t * x_1
  u   = x_1 - x_0                       (the OT velocity field)
  loss = MSE( flow_net(x_t, t, h), u )  where h = backbone hidden state

Sampling (a few Euler steps):
  x = x_0 ~ N(0, I)
  for k in 0..K-1:  x += (1/K) * flow_net(x, k/K, h)
  return x

The flow_net is a small MLP conditioned on the backbone hidden state h
at each frame, the noisy sample x_t, and a sinusoidal embedding of t.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: [...] in [0,1] → [..., dim] sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
    )
    args = t.unsqueeze(-1) * freqs * 2 * math.pi  # [..., half]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.cat([emb, torch.zeros(*emb.shape[:-1], dim - emb.shape[-1],
                                          device=t.device)], dim=-1)
    return emb


class FlowHead(nn.Module):
    """Predicts the flow velocity field for continuous mel output."""

    def __init__(self, dim: int, n_mels: int = 80, hidden: int = 512,
                 t_dim: int = 128):
        super().__init__()
        self.n_mels = n_mels
        self.t_dim = t_dim
        self.x_proj = nn.Linear(n_mels, hidden)
        self.h_proj = nn.Linear(dim, hidden)
        self.t_proj = nn.Linear(t_dim, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_mels),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                h: torch.Tensor) -> torch.Tensor:
        """x_t: [B,T,n_mels]  t: [B,T] in [0,1]  h: [B,T,dim]
        Returns velocity [B,T,n_mels]."""
        t_emb = sinusoidal_time_emb(t, self.t_dim).to(x_t.dtype)
        z = self.x_proj(x_t) + self.h_proj(h) + self.t_proj(t_emb)
        return self.net(z)

    def flow_loss(self, target_mel: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Conditional OT flow-matching loss.
        target_mel: [B,T,n_mels] in [0,1]   h: [B,T,dim]"""
        B, T, M = target_mel.shape
        x0 = torch.randn_like(target_mel)
        t = torch.rand(B, T, device=target_mel.device, dtype=target_mel.dtype)
        x_t = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * target_mel
        u = target_mel - x0  # target velocity
        pred = self.forward(x_t, t, h)
        return ((pred - u) ** 2).mean()

    @torch.no_grad()
    def sample(self, h: torch.Tensor, n_steps: int = 8) -> torch.Tensor:
        """Euler-integrate the ODE to sample mel vectors.
        h: [B,T,dim] → returns mel [B,T,n_mels] (clamped to [0,1])."""
        B, T, _ = h.shape
        x = torch.randn(B, T, self.n_mels, device=h.device, dtype=h.dtype)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t = torch.full((B, T), k * dt, device=h.device, dtype=h.dtype)
            v = self.forward(x, t, h)
            x = x + dt * v
        return x.clamp(0.0, 1.0)


if __name__ == "__main__":
    torch.manual_seed(0)
    dim, n_mels = 768, 80
    fh = FlowHead(dim=dim, n_mels=n_mels)
    print(f"FlowHead params: {sum(p.numel() for p in fh.parameters())/1e6:.2f}M")
    B, T = 4, 160
    h = torch.randn(B, T, dim)
    target = torch.rand(B, T, n_mels)  # in [0,1]
    loss = fh.flow_loss(target, h)
    print(f"flow_loss on random init: {loss.item():.4f}  (random target → ~1.0+)")
    sampled = fh.sample(h, n_steps=8)
    print(f"sampled shape: {tuple(sampled.shape)}  range [{sampled.min():.2f}, {sampled.max():.2f}]")
    # Quick sanity: can it overfit one example?
    opt = torch.optim.Adam(fh.parameters(), lr=1e-3)
    for i in range(200):
        opt.zero_grad()
        l = fh.flow_loss(target, h)
        l.backward()
        opt.step()
    print(f"flow_loss after 200 steps overfitting: {l.item():.4f}  (should drop)")
    s = fh.sample(h, n_steps=16)
    err = (s - target).abs().mean()
    print(f"sample vs target MAE after overfit: {err.item():.4f}  (should be small)")
