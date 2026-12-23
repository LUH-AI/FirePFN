# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Gated DeltaNet in plain PyTorch, for devices without Triton (Apple MPS, CPU).

Same recurrence as the vendored fla kernels (_vendor/fla/ops/gated_delta_rule). With the decay
a_t = exp(-exp(A_log) softplus(g_t + dt_bias)), b_t = sigmoid(beta_t) and unit-norm q, k, per head:

    u_t = b_t (v_t - a_t S_{t-1} k_t)
    S_t = a_t S_{t-1} + u_t k_t^T
    y_t = S_t q_t / sqrt(dim k)

Given the state at a chunk's start, the u_t of the chunk solve a unit lower triangular system. Its
inverse does not depend on that state, so it is computed for all chunks at once; only the states at
the chunk boundaries are computed one after the other.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from firepfn.model.mamba3_torch import GatedRMSNorm, gated_rms_norm


def _unit_lower_inverse(L: Tensor) -> Tensor:
    """Inverse of unit lower triangular (N, T, T) matrices, T a power of two. Doubles the size of
    the inverted diagonal blocks each step: [[A, 0], [C, D]]^-1 = [[A^-1, 0], [-D^-1 C A^-1, D^-1]]."""
    T = L.shape[-1]
    i = torch.arange(T, device=L.device)
    inv = torch.eye(T, device=L.device, dtype=L.dtype).expand_as(L)
    b = 1
    while b < T:
        block = i // b
        corner = (block[:, None] % 2 == 1) & (block[None, :] == block[:, None] - 1)
        inv = inv - inv @ (L * corner) @ inv
        b *= 2
    return inv


def gated_delta_rule(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, A_log: Tensor,
                     dt_bias: Tensor, state: Tensor | None = None, chunk_size: int = 64):
    """q, k: (B, L, H, K), v: (B, L, H, V), g, beta: (B, L, H) before their activations, A_log,
    dt_bias: (H,), state: the final state of the preceding rows or None; chunk_size: a power of two.
    Returns (y (B, L, H, V) in v's dtype, final state (B, H, V, K))."""
    with torch.autocast(v.device.type, enabled=False):
        B, L, H, V = v.shape
        K, T = k.shape[-1], chunk_size
        C = -(-L // T)

        def chunks(x):                                                     # (B, L, H, d) -> (BHC, T, d)
            x = F.pad(x, (0, 0, 0, 0, 0, C * T - L))                       # zero rows leave the state as is
            return x.transpose(1, 2).reshape(B * H * C, T, x.shape[-1])

        q, k = (x.float() for x in (q, k))
        q, k = (x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt() for x in (q, k))
        log_a = -A_log.float().exp() * F.softplus(g.float() + dt_bias.float())
        q, k, v32 = chunks(q), chunks(k), chunks(v.float())
        b = chunks(torch.sigmoid(beta.float()).unsqueeze(-1))              # (BHC, T, 1)
        c = chunks(log_a.unsqueeze(-1)).cumsum(1)                          # log decay since the chunk start
        decay = (c - c.transpose(1, 2)).clamp(max=0.0).exp().tril()        # row i's weight at row t >= i
        eye = torch.eye(T, device=v.device)
        inv = _unit_lower_inverse(eye + (b * decay * (k @ k.transpose(1, 2))).tril(-1))

        # u = u_v - u_k S^T for the state S at the chunk's start
        u_v, u_k = inv @ (b * v32), inv @ (b * c.exp() * k)
        k_end = decay[:, -1].unsqueeze(-1) * k                             # keys decayed to the chunk's end
        step = c[:, -1:].exp() * torch.eye(K, device=v.device) - u_k.transpose(1, 2) @ k_end
        add = u_v.transpose(1, 2) @ k_end
        step, add = step.view(B, H, C, K, K).unbind(2), add.view(B, H, C, V, K).unbind(2)
        S = v32.new_zeros(B, H, V, K) if state is None else state
        starts = []
        for M, A in zip(step, add):
            starts.append(S)
            S = S @ M + A
        S0 = torch.stack(starts, 2).view(B * H * C, V, K).transpose(1, 2)

        y = (decay * (q @ k.transpose(1, 2))) @ (u_v - u_k @ S0) + c.exp() * (q @ S0)
        y = (y * K ** -0.5).view(B, H, C * T, V)[:, :, :L].transpose(1, 2)
        return y.to(v.dtype), S


def _short_conv(x: Tensor, weight: Tensor, tail: Tensor | None):
    """silu of the depthwise causal convolution of x (B, L, D) with weight (D, 1, W). tail: the last
    W - 1 rows before x or None. Returns (output in x's dtype, the new tail)."""
    W, L = weight.shape[-1], x.shape[1]
    x = F.pad(x, (0, 0, W - 1, 0)) if tail is None else torch.cat([tail, x], 1)
    y = sum(x[:, i:i + L].float() * weight[:, 0, i].float() for i in range(W))
    return F.silu(y).to(x.dtype), x[:, L:]


def gated_deltanet_forward(m: nn.Module, x: Tensor, past_key_values=None, use_cache: bool = False):
    """fla's GatedDeltaNet.forward for the module ``m`` (fla's, or GatedDeltaNet below), as far as
    FirePFN uses it. past_key_values: a deltanet._SegmentState or None."""
    last = past_key_values[m.layer_idx] if past_key_values is not None else None
    tails = last["conv_state"] if last is not None else (None, None, None)
    (q, tq), (k, tk), (v, tv) = (
        _short_conv(proj(x), conv.weight, tail) for proj, conv, tail in
        zip((m.q_proj, m.k_proj, m.v_proj), (m.q_conv1d, m.k_conv1d, m.v_conv1d), tails))
    o, state = gated_delta_rule(
        q.unflatten(-1, (m.num_heads, -1)), k.unflatten(-1, (m.num_heads, -1)),
        v.unflatten(-1, (m.num_heads, -1)), m.a_proj(x), m.b_proj(x), m.A_log, m.dt_bias,
        last["recurrent_state"] if last is not None else None)
    if use_cache:
        past_key_values.update(recurrent_state=state, conv_state=(tq, tk, tv))
    o = gated_rms_norm(o, m.g_proj(x).unflatten(-1, (m.num_heads, -1)), m.o_norm.weight, m.o_norm.eps)
    return m.o_proj(o.flatten(-2)), None, past_key_values


class GatedDeltaNet(nn.Module):
    """Parameter-compatible stand-in for fla's GatedDeltaNet with its default options."""

    def __init__(self, hidden_size: int, head_dim: int, num_heads: int, expand_v: float = 2.0,
                 layer_idx=None, mode: str = "chunk", conv_size: int = 4, norm_eps: float = 1e-5):
        super().__init__()
        self.num_v_heads = self.num_heads = num_heads
        self.head_k_dim, self.head_v_dim = head_dim, int(head_dim * expand_v)
        self.key_dim, self.value_dim = num_heads * self.head_k_dim, num_heads * self.head_v_dim
        self.layer_idx = layer_idx
        for name, dim in (("q", self.key_dim), ("k", self.key_dim), ("v", self.value_dim),
                          ("a", num_heads), ("b", num_heads), ("g", self.value_dim)):
            setattr(self, f"{name}_proj", nn.Linear(hidden_size, dim, bias=False))
        for name, dim in (("q", self.key_dim), ("k", self.key_dim), ("v", self.value_dim)):
            setattr(self, f"{name}_conv1d", nn.Conv1d(dim, dim, conv_size, groups=dim, bias=False))
        self.A_log = nn.Parameter(torch.empty(num_heads).uniform_(1e-4, 16).log())
        dt = torch.empty(num_heads).uniform_(math.log(1e-3), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))     # inverse of softplus
        self.A_log._no_weight_decay = self.dt_bias._no_weight_decay = True
        self.o_norm = GatedRMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
