# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""FirePFN: a tabular foundation model for in-context classification and regression."""

from firepfn.classifier import FirePFNClassifier  # noqa: E402
from firepfn.regressor import FirePFNRegressor  # noqa: E402

__version__ = "0.0.4"


def warmup(force: bool = False, regression: bool = False, **params) -> dict:
    """``FirePFNClassifier(**params).warmup(force=force)`` (``FirePFNRegressor`` with
    ``regression=True``): load the weights and, on a GPU without shipped kernel configurations,
    autotune every kernel key a fit can reach."""
    cls = FirePFNRegressor if regression else FirePFNClassifier
    return cls(**params).warmup(force=force)


__all__ = ["FirePFNClassifier", "FirePFNRegressor", "warmup", "__version__"]
