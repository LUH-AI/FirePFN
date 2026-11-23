# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""FIRE-PFN: a tabular foundation model for in-context classification."""
__version__ = "1.0.0.dev0"

from firepfn.classifier import FIREPFNClassifier  # noqa: E402
__all__ = ["FIREPFNClassifier", "__version__"]
