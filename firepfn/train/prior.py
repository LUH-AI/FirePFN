# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Synthetic training data: the TabICLv2 graph_scm prior (``tabicl`` package) as a DataLoader.
Regression configs (``tabicl_regression``) draw the same tables with continuous targets."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from firepfn.train._tabicl_dataset import PriorDataset


def build_prior_dataset(cfg: dict) -> PriorDataset:
    """TabICL PriorDataset for the training config (see firepfn/train/configs.py)."""
    from tabicl.prior.graph_lib._config import PriorConfig
    prior_config = PriorConfig(
        add_gaussian_noise=cfg["tabicl_graph_noise"],
        filter_unpredictable_graphs=cfg["tabicl_filter_unpredictable_graphs"],
        filter_unpredictable_datasets=cfg["tabicl_filter_unpredictable_datasets"],
        allow_act_warping=cfg["tabicl_allow_act_warping"],
        min_n_nodes=cfg["tabicl_min_n_nodes"],
        max_n_nodes=cfg["tabicl_max_n_nodes"],
        cauchy_dag_offset=cfg["tabicl_cauchy_dag_offset"],
    )
    tables_per_micro_step = math.ceil(cfg["batch_size"] / cfg["aggregate_k_gradients"])
    return PriorDataset(
        batch_size=tables_per_micro_step,
        batch_size_per_gp=cfg["tabicl_batch_size_per_gp"],
        min_features=cfg["tabicl_min_features"],
        max_features=cfg["tabicl_max_features"],
        max_classes=cfg["max_num_classes"],
        min_seq_len=None,
        max_seq_len=cfg["bptt"],
        log_seq_len=False,
        log_n_features=False,
        seq_len_per_gp=False,
        min_train_size=cfg["tabicl_min_train_size"],
        max_train_size=cfg["tabicl_max_train_size"],
        replay_small=False,
        prior_type=cfg["tabicl_prior_type"],
        # continuous targets (outlier-clipped and standardized by the prior, no class assignment)
        regression=bool(cfg.get("tabicl_regression", False)),
        config=prior_config,
        n_jobs=1,   # parallelism comes from the DataLoader workers
        device="cpu",
    )


def build_prior_loader(cfg: dict) -> DataLoader:
    """Infinite DataLoader of TabICL batches, one micro-step of tables per item."""
    workers = cfg["tabicl_n_jobs"]
    return DataLoader(build_prior_dataset(cfg), batch_size=None, shuffle=False, num_workers=workers,
                      prefetch_factor=4 if workers > 0 else None, pin_memory=True)


def to_micro_batch(batch_item, num_features: int, normalize_by_used_features: bool = True):
    """One PriorDataset batch (X (B, T, F), y (B, T), d (B,), seq_lens, train_sizes) ->
    x (T, B, num_features), y (T, B) float, train size.

    TabICL standardizes every feature column, but inference (FeatureCountScaler) and the original
    TabPFN prior divide by n_features / max_features; the same rescaling is applied here (d = real
    width of each table). Padded columns are zero and stay zero.
    """
    X, y, d, _, train_sizes = batch_item
    if X.is_nested:
        raise ValueError("expected dense batches (seq_len_per_gp=False)")
    y = y.float()
    if normalize_by_used_features:
        X = X * (num_features / d.to(torch.float32).clamp(min=1)).to(X.device, X.dtype)[:, None, None]
    x = X.transpose(0, 1)
    if x.shape[-1] < num_features:
        x = F.pad(x, (0, num_features - x.shape[-1]))
    return x, y.transpose(0, 1), int(train_sizes[0])
