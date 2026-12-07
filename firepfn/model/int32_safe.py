# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""32-bit indexing guards for kernels that FirePFN runs over the full context at inference.

See _patch_torch_layernorm (torch.nn.LayerNorm > 2**32 elements). The gated RMSNorm of Hydra2 is
chunked in firepfn.model.hydra2._gated_norm_int32_safe.

This module used to wrap mamba_ssm's fused layer norm as well; FirePFN's blocks use
torch.nn.LayerNorm (firepfn/model/_mamba_block.py: no fused add+norm), so nothing called that
kernel, and importing it only to patch it loaded all of mamba_ssm (several seconds per process).
"""
from __future__ import annotations

import torch

_patched = False


def _patch_torch_layernorm():
    """torch.nn.LayerNorm (CUDA, torch 2.9.1) is wrong on one tensor of more than 2**32 elements:
    on (6M, 768) the rows past 2**32 / 768 ~ 5.59M come out wrong and the overflowing writes wrap
    onto the first rows. FirePFN's block norms, norm_f and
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
    """Apply once per process. Returns True if this call applied the patch."""
    global _patched
    if _patched:
        return False
    _patched = True
    _patch_torch_layernorm()
    return True
