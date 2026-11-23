# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""32-bit indexing guards for kernels that FIRE-PFN runs over the full context at inference.

See _patch_torch_layernorm (torch.nn.LayerNorm > 2**32 elements) and, below, mamba_ssm's fused
layer norm.

mamba_ssm's fused layer norm (`mamba_ssm.ops.triton.layer_norm._layer_norm_fwd`, used by every
HydraBlock's pre-norm / fused add+norm, RMSNorm modules and the backbone's final norm_f) addresses
rows as ``row * stride_x_row`` with ``row = tl.program_id(0)`` in int32. On a (N, 768) context
that overflows from row 2**31 / 768 ~ 2.8M on: those rows silently read and write the wrong
memory -- finite garbage at 3-4M context rows (AUC barely moved, since the first 2.8M rows were
intact), garbage blowing up to NaN predictions at 6M.

patch() wraps _layer_norm_fwd so calls whose ``rows * max(row strides)`` would reach 2**31 run
over row chunks written into preallocated outputs. Below that it is the original single call.
Only the inference configuration is chunked (no dropout / x1 / rowscale / weight1); anything
else at that size raises instead of silently corrupting.
"""
from __future__ import annotations

import torch

_INT32_MAX = 2**31 - 1
_patched = False


def _rows_per_chunk(*tensors):
    stride = max([t.stride(0) for t in tensors if t is not None] + [1])
    n = max([t.shape[-1] for t in tensors if t is not None] + [1])
    return max(1, (_INT32_MAX - n) // max(stride, n))


def _make_chunked(orig):
    def _layer_norm_fwd(x, weight, bias, eps, residual=None, x1=None, weight1=None, bias1=None,
                        dropout_p=0.0, rowscale=None, out_dtype=None, residual_dtype=None,
                        is_rms_norm=False, return_dropout_mask=False, **kw):
        M = x.shape[0]
        rows = _rows_per_chunk(x, residual)
        args = dict(x1=x1, weight1=weight1, bias1=bias1, dropout_p=dropout_p, rowscale=rowscale,
                    out_dtype=out_dtype, residual_dtype=residual_dtype, is_rms_norm=is_rms_norm,
                    return_dropout_mask=return_dropout_mask, **kw)
        if M <= rows:
            return orig(x, weight, bias, eps, residual=residual, **args)
        if x1 is not None or weight1 is not None or rowscale is not None or dropout_p > 0.0:
            raise RuntimeError(
                f"mamba_ssm layer norm over {M} rows would overflow int32 offsets, and the "
                "row-chunked fallback (firepfn.model.int32_safe) only covers the inference "
                "configuration (no dropout / x1 / rowscale / weight1)")
        y = mean = rstd = residual_out = None
        aliases_x = False
        for s in range(0, M, rows):
            e = min(M, s + rows)
            xs = x[s:e]
            ys, _, ms, rs, ros, *_ = orig(xs, weight, bias, eps,
                                          residual=None if residual is None else residual[s:e], **args)
            if y is None:
                y = torch.empty(M, ys.shape[1], device=x.device, dtype=ys.dtype)
                rstd = torch.empty(M, device=x.device, dtype=rs.dtype)
                mean = None if ms is None else torch.empty(M, device=x.device, dtype=ms.dtype)
                aliases_x = ros is xs
                if not aliases_x:
                    residual_out = torch.empty(M, ros.shape[1], device=x.device, dtype=ros.dtype)
            y[s:e] = ys
            rstd[s:e] = rs
            if mean is not None:
                mean[s:e] = ms
            if not aliases_x:
                residual_out[s:e] = ros
            del ys, ros
        return y, None, mean, rstd, (x if aliases_x else residual_out), None, None, None

    _layer_norm_fwd._firepfn_int32_safe = True
    return _layer_norm_fwd


def _patch_torch_layernorm():
    """torch.nn.LayerNorm (CUDA, torch 2.9.1) is wrong on one tensor of more than 2**32 elements:
    on (6M, 768) the rows past 2**32 / 768 ~ 5.59M come out wrong and the overflowing writes wrap
    onto the first rows. FIRE-PFN's block norms, norm_f and
    the cross-attention's norm_kv run over all context rows, which gave NaN predictions at 6M.
    Without gradients, inputs of >= 2**31 elements are normalized in row chunks instead."""
    import torch.nn as nn
    import torch.nn.functional as F
    if getattr(nn.LayerNorm.forward, "_firepfn_int32_safe", False):
        return
    orig = nn.LayerNorm.forward

    def forward(self, input):
        if torch.is_grad_enabled() or input.numel() < 2**31:
            return orig(self, input)
        n = 1
        for s in self.normalized_shape:
            n *= s
        flat = input.reshape(-1, n)
        out = torch.empty_like(flat)
        rows = max(1, (2**31 - 1) // n)
        for s in range(0, flat.shape[0], rows):
            out[s:s + rows] = F.layer_norm(flat[s:s + rows].view(-1, *self.normalized_shape),
                                           self.normalized_shape, self.weight, self.bias,
                                           self.eps).view(-1, n)
        return out.view(input.shape)

    forward._firepfn_int32_safe = True
    nn.LayerNorm.forward = forward


def patch() -> bool:
    """Apply once per process. Returns True if mamba_ssm's layer norm was patched."""
    global _patched
    if _patched:
        return False
    _patched = True
    _patch_torch_layernorm()
    try:
        import mamba_ssm.ops.triton.layer_norm as ln
    except ImportError:
        return False
    if getattr(ln._layer_norm_fwd, "_firepfn_int32_safe", False):
        return False
    ln._layer_norm_fwd = _make_chunked(ln._layer_norm_fwd)
    return True
