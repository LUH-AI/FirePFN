# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Device and precision defaults shared by the estimators."""
from __future__ import annotations

import torch

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def default_device() -> str:
    """CUDA, then Apple MPS, then the CPU, whichever is available first."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def autocast(device, precision: str | None):
    """Autocast context for ``device``. precision None: bf16 with CUDA and fp32 elsewhere (on MPS bf16
    is not faster). The CPU always runs in fp32."""
    if precision is not None and precision not in _DTYPES:
        raise ValueError(f"precision must be 'bf16', 'fp16' or 'fp32', got {precision!r}")
    kind = torch.device(device).type
    dtype = _DTYPES[precision or ("bf16" if kind == "cuda" else "fp32")]
    return torch.amp.autocast(kind, enabled=dtype is not None and kind != "cpu",
                              dtype=dtype or torch.float16)
