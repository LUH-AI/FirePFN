# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Optimizer, learning-rate schedule, gradient clipping and the linear-attention penalty."""
from __future__ import annotations

import math
import re

import torch
from torch.optim.lr_scheduler import LambdaLR

from firepfn.model.linear_attention import RowLinearAttentionBranch


def make_optimizer(model, lr: float, weight_decay: float, cross_attn_wd: float, linattn_qk_wd: float):
    """AdamW with parameter groups:

    * Hydra2's D skip parameters (``*.D``): no weight decay, 0.1x learning rate;
    * parameters tagged ``_no_weight_decay`` (biases of the SSM gates, B/C biases, dt bias,
      length-temperature alphas): no weight decay;
    * the linear attention's q/k projections (``_qk_weight_decay``): ``linattn_qk_wd``;
    * cross-attention q/k/v/out and the linear attention's v projection
      (``_extra_weight_decay``): ``cross_attn_wd``;
    * everything else: ``weight_decay``.

    Frozen parameters (the pretrained Kumo encoder) are not optimized.
    """
    decay, no_decay, d_slow, decay_extra, decay_qk = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".D") and p.dim() == 1:
            d_slow.append(p)
        elif getattr(p, "_no_weight_decay", False):
            no_decay.append(p)
        elif getattr(p, "_qk_weight_decay", False):
            decay_qk.append(p)
        elif getattr(p, "_extra_weight_decay", False):
            decay_extra.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
        {"params": d_slow, "weight_decay": 0.0, "lr": lr * 0.1},
        {"params": decay_extra, "weight_decay": cross_attn_wd},
        {"params": decay_qk, "weight_decay": linattn_qk_wd},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)


def cosine_schedule_with_warmup(optimizer, warmup_epochs: int, total_epochs: int, last_epoch: int = -1):
    """Linear warmup to the base learning rate, then half a cosine down to 0 (stepped per epoch)."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda, last_epoch)


_MIXER_PARAM_RE = re.compile(r"\.mixer\.(ssm|attn|deltanet)\.")


def clip_grad_norm_per_group(model, max_norm: float) -> dict:
    """Clip the gradients of each backbone mixer kind (ssm / attn / deltanet, across all blocks)
    and of everything else ("trunk") separately, so one diverging component cannot rescale the
    others' updates. Returns {group: pre-clip norm}."""
    groups = {"ssm": [], "attn": [], "deltanet": [], "trunk": []}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        m = _MIXER_PARAM_RE.search(name)
        groups[m.group(1) if m else "trunk"].append(p)
    return {g: torch.nn.utils.clip_grad_norm_(ps, max_norm) for g, ps in groups.items() if ps}


class AdaptiveClipThreshold:
    """Clip threshold max(floor, mult * EMA of recent accepted pre-clip norms), capped at `cap`."""

    def __init__(self, floor: float = 0.3, cap: float = 1.0, decay: float = 0.98, mult: float = 3.0):
        self.floor, self.cap, self.decay, self.mult = floor, cap, decay, mult
        self.ema = None

    def value(self) -> float:
        v = self.floor if self.ema is None else max(self.floor, self.ema * self.mult)
        return min(v, self.cap) if self.cap is not None else v

    def update(self, grad_norm: float):
        self.ema = grad_norm if self.ema is None else self.decay * self.ema + (1 - self.decay) * grad_norm

    def state_dict(self):
        return {"ema": self.ema}

    def load_state_dict(self, sd):
        self.ema = sd.get("ema")


def s_norm_penalty(model, mult: float):
    """Penalty on the linear attention's context-matrix norms ||S|| of the last forward pass:
    each layer's ||S|| is compared with mult * median over the layers (detached) and penalised by
    relu(||S|| / threshold - 1)^2 -- catches one layer's S running away from the others. None if
    fewer than two linear-attention layers ran."""
    s = [m._last_s_norm for m in model.modules()
         if isinstance(m, RowLinearAttentionBranch) and m._last_s_norm is not None]
    if len(s) < 2:
        return None
    threshold = torch.stack([v.detach() for v in s]).median() * mult
    return torch.stack([torch.relu(v / threshold - 1.0) ** 2 for v in s]).mean()
