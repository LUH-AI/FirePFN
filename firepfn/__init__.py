# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""FirePFN: a tabular foundation model for in-context classification."""
__version__ = "0.0.4"

from firepfn.classifier import FirePFNClassifier  # noqa: E402


def warmup(force: bool = False, **params) -> dict:
    """``FirePFNClassifier(**params).warmup(force=force)``: load the weights and, on a GPU without
    shipped kernel configurations, autotune every kernel key a fit can reach."""
    return FirePFNClassifier(**params).warmup(force=force)


__all__ = ["FirePFNClassifier", "__version__", "warmup"]
