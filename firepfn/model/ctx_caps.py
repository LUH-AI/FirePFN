# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Length caps for the log(n) attention temperatures (long contexts without retraining).

FirePFN was trained on contexts of at most 32,768 rows. Two parts of the network scale attention logits with
log(n) of the context length n: the Kumo encoder's inducing-point column summaries (LogScale, a_h * log n) and
the cross-attention / regression-retrieval length temperature (alpha * log n). Far beyond the training range these
temperatures over-sharpen the attention and accuracy drops below that of a 100k-row context subsample (2026-12
diagnosis: the encoder temperature is the main cause, the head temperature second, the SSM backbone negligible).
Evaluating log(n) at min(n, cap) instead, while every context row is still used, removes the degradation.

The estimators set the caps for the duration of fit / predict from their ``encoder_temp_cap`` and
``head_temp_cap`` parameters (:func:`use`). Code that calls the network directly can set them with
:func:`use` too, or with the environment variables ``FIREPFN_ENC_LOGSCALE_CAP`` / ``FIREPFN_LEN_TEMP_CAP``
(read only when no estimator / :func:`use` setting is active; unset or 0 = no cap).
"""
from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Optional

_UNSET = object()
_caps: contextvars.ContextVar = contextvars.ContextVar("firepfn_ctx_caps", default=_UNSET)


def _env(name) -> Optional[int]:
    v = os.environ.get(name)
    return int(v) if v and int(v) > 0 else None


def _check(name, cap) -> Optional[int]:
    if cap is None:
        return None
    if isinstance(cap, bool) or int(cap) != cap or cap < 2:
        raise ValueError(f"{name} must be None or an integer >= 2, got {cap!r}")
    return int(cap)


def enc_logscale_cap() -> Optional[int]:
    v = _caps.get()
    return _env("FIREPFN_ENC_LOGSCALE_CAP") if v is _UNSET else v[0]


def len_temp_cap() -> Optional[int]:
    v = _caps.get()
    return _env("FIREPFN_LEN_TEMP_CAP") if v is _UNSET else v[1]


@contextlib.contextmanager
def use(encoder_temp_cap: Optional[int], head_temp_cap: Optional[int]):
    """Caps active inside the block (None = no cap); overrides the environment variables."""
    token = _caps.set((_check("encoder_temp_cap", encoder_temp_cap), _check("head_temp_cap", head_temp_cap)))
    try:
        yield
    finally:
        _caps.reset(token)


def cap_len(n, cap):
    """min(n, cap) for an int or a tensor of lengths; n unchanged without a cap."""
    if cap is None:
        return n
    if hasattr(n, "clamp"):
        return n.clamp(max=cap)
    return min(int(n), cap)
