# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""FirePFN: a tabular foundation model for in-context classification and regression."""
__version__ = "0.0.1a"

from firepfn.classifier import FirePFNClassifier  # noqa: E402
from firepfn.regressor import FirePFNRegressor  # noqa: E402
__all__ = ["FirePFNClassifier", "FirePFNRegressor", "__version__"]
