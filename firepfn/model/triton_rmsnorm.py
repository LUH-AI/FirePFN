# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Fused RMSNorm forward (one read, one write, fp32 math in registers) for no-grad inference.

torch 2.9's F.rms_norm runs as a chain of elementwise/reduction kernels with full-size
intermediates; on the frozen Kumo encoder's token tensors (rows x 256, and rows x 64 for the
per-head q/k norms) it reaches ~0.4-1.3 TB/s, this kernel ~6 TB/s
(one encoder block 1.6x faster). The reduction is over one row (<= a few K elements), so each
program normalizes BLOCK_M whole rows and needs no workspace.

Same semantics as F.rms_norm(x, (N,), weight, eps): eps=None -> fp32 epsilon for bf16/fp16 (ATen opmath); output
in x's dtype. Forward only -- use it only without autograd (rms_norm() falls back otherwise).
Disable with FIREPFN_FUSED_RMSNORM=0.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


if triton is not None:
    @triton.jit
    def _rms_kernel(X, W, Y, M, N, eps, HAS_W: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        offs = rows[:, None] * N + cols[None, :]
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / N + eps)
        y = x * r[:, None]
        if HAS_W:
            w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
            y = y * w[None, :]
        tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


def enabled() -> bool:
    return triton is not None and os.environ.get("FIREPFN_FUSED_RMSNORM", "1") != "0"


def _fused(x: torch.Tensor, weight, eps: float) -> torch.Tensor:
    N = x.shape[-1]
    x2 = x.reshape(-1, N)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = torch.empty(x2.shape, device=x.device, dtype=x.dtype)
    M = x2.shape[0]
    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_M = max(1, 4096 // BLOCK_N)
    w = weight if weight is not None else x2
    _rms_kernel[(triton.cdiv(M, BLOCK_M),)](x2, w, y, M, N, eps, HAS_W=weight is not None,
                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y.view(x.shape)


def rms_norm(x: torch.Tensor, normalized_shape, weight=None, eps=None) -> torch.Tensor:
    """F.rms_norm over the last dim; fused kernel when no autograd graph is needed."""
    if (not enabled() or not x.is_cuda or torch.is_grad_enabled() or len(normalized_shape) != 1
            or x.dtype not in (torch.float32, torch.bfloat16, torch.float16) or x.shape[-1] > 8192):
        return F.rms_norm(x, normalized_shape, weight, eps)
    if eps is None:
        # ATen's rms_norm defaults to the epsilon of the *opmath* type (fp32 for bf16/fp16 inputs),
        # not finfo(x.dtype).eps as the docs suggest; 2^-7 (bf16) visibly shrinks small rows.
        eps = torch.finfo(torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype).eps
    if weight is not None and weight.dtype != x.dtype:
        weight = weight.to(x.dtype)
    return _fused(x, weight, float(eps))
