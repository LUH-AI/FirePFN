# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Evaluation of FIRE-PFN as in the paper (install with ``pip install "fire-pfn[eval]"``).

* :mod:`firepfn.eval.tabarena` -- TabArena classification tasks (official splits and metrics);
* :mod:`firepfn.eval.runtime` -- fit + predict time and peak GPU memory against the number of
  context rows;
* :mod:`firepfn.eval.analysis` -- leaderboard, tables and plots from result CSVs, against the
  baseline results shipped in ``results/``;
* :mod:`firepfn.eval.plots` -- the plotting functions used by the analysis.

Baselines are not run by this package: their results (produced with the same harness) are
shipped as CSV files.
"""
