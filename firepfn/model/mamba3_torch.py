# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Mamba-3 SISO scan and gated RMSNorm in plain PyTorch, for devices without Triton (Apple MPS, CPU).

Same recurrence as the vendored Triton kernel (_vendor/mamba_ssm/ops/triton/mamba3) without rotary
angles (rope_fraction = 0). With alpha = exp(ADT) and s = sigmoid(Trap), per head:

    S_t = alpha_t * (S_{t-1} + dt_t (1 - s_t) v_{t-1} k_{t-1}^T) + dt_t s_t v_t k_t^T
    y_t = S_t q_t

As in the kernel, row t's weight also carries its share of row t+1, so the sequence is processed in
chunks: a causal (chunk x chunk) product within the chunk plus the state at the chunk's start.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


def gated_rms_norm(x: Tensor, z: Tensor, weight: Tensor, eps: float) -> Tensor:
    """rms_norm(x) * weight * silu(z), computed in fp32 and returned in x's dtype."""
    xf = x.float()
    xf = xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()
    return (xf * nn.functional.silu(z.float())).to(x.dtype)


class GatedRMSNorm(nn.Module):
    """Parameter-compatible stand-in for mamba_ssm's RMSNorm(norm_before_gate=True)."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, norm_before_gate: bool = True,
                 device=None, dtype=None):
        super().__init__()
        assert norm_before_gate, "only norm(x) * silu(z) is implemented"
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        return gated_rms_norm(x, z, self.weight, self.eps)


def mamba3_siso_scan(Q: Tensor, K: Tensor, V: Tensor, ADT: Tensor, DT: Tensor, Trap: Tensor,
                     Q_bias: Tensor, K_bias: Tensor, state=None, chunk_size: int = 256):
    """Q, K: (B, L, G, N), V: (B, L, H, P), ADT / DT / Trap: (B, H, L), Q_bias / K_bias: (G, N),
    state: the final state of the preceding rows or None. Returns (y (B, L, H, P) in V's dtype,
    final state (S (B, H, P, N), k (B, H, N), v (B, H, P)))."""
    with torch.autocast(V.device.type, enabled=False):
        B, L, H, P = V.shape
        G, N = Q.shape[2:]
        ADT, DT, trap = ADT.float(), DT.float(), torch.sigmoid(Trap.float())
        own = DT * trap                                                    # row t's weight in S_t
        carry = DT * (1.0 - trap)                                          # row t-1's weight in S_t
        weight = own + nn.functional.pad(carry[..., 1:], (0, 1))

        if state is None:
            S = V.new_zeros(B, H, P, N, dtype=torch.float32)
        else:
            S, k_prev, v_prev = state
            S = S + carry[..., 0, None, None] * v_prev.unsqueeze(-1) * k_prev.unsqueeze(-2)

        ys = []
        for s in range(0, L, chunk_size):
            e = min(L, s + chunk_size)
            q = (Q[:, s:e].float() + Q_bias).transpose(1, 2)               # (B, G, T, N)
            k = (K[:, s:e].float() + K_bias).transpose(1, 2)
            v = V[:, s:e].float().transpose(1, 2)                          # (B, H, T, P)
            c = ADT[..., s:e].cumsum(-1)                                   # log decay since the chunk start
            w = weight[..., s:e]
            qk = (q @ k.transpose(-1, -2)).repeat_interleave(H // G, 1)    # (B, H, T, T)
            q, k = q.repeat_interleave(H // G, 1), k.repeat_interleave(H // G, 1)
            mix = (c.unsqueeze(-1) - c.unsqueeze(-2)).clamp(max=0.0).exp() * w.unsqueeze(-2)
            mix = mix.tril(-1) + torch.diag_embed(own[..., s:e])
            y = (qk * mix) @ v + (q @ S.transpose(-1, -2)) * c.exp().unsqueeze(-1)
            ys.append(y.transpose(1, 2).to(V.dtype))
            left = (c[..., -1:] - c).exp() * w                             # weights at the chunk's end
            S = S * c[..., -1, None, None].exp() + (v * left.unsqueeze(-1)).transpose(-1, -2) @ k
        return torch.cat(ys, 1), (S, k[:, :, -1], v[:, :, -1])
