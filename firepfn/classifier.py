# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""scikit-learn interface of FIRE-PFN.

    from firepfn import FIREPFNClassifier
    clf = FIREPFNClassifier(model_path="fire-pfn.ckpt").fit(X_train, y_train)
    proba = clf.predict_proba(X_test)

``fit`` preprocesses the training rows and encodes them once per ensemble member (encoder, label
embedding, backbone); ``predict_proba`` only encodes the query rows and cross-attends to that
cache.
"""
from __future__ import annotations

import contextlib
import os
import warnings
from typing import Optional

import numpy as np
import sklearn.base
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

# Loaded models, keyed by (model_path, device): fitting many classifiers (e.g. the base problems of
# a class decomposition) loads the weights once.
_model_cache: dict = {}


def _member_batch_rows() -> int:
    """Context rows (members x rows) one batched context-cache build may use."""
    v = os.environ.get("FIREPFN_MEMBER_BATCH_ROWS")
    if v:
        return int(v)
    from firepfn.model.stream_infer import stream_ctx_rows
    return stream_ctx_rows() or 262144


class FIREPFNClassifier(BaseEstimator, ClassifierMixin):
    """FIRE-PFN classifier.

    Parameters
    ----------
    model_path : str
        Checkpoint file (release or training format, see firepfn.loading).
    n_estimators : int, default=1
        Ensemble members; each sees its own circular class shift, feature shift and context-row
        shift of the data (see firepfn.ensemble). Logits are averaged.
    max_features : int, default=200
        Feature budget: wider tables are reduced to this many columns by ``feature_selection``;
        also the reference of the feature-count scaling.
    feature_selection : str, default="f_classif"
        See firepfn.preprocessing.make_preprocessing_pipeline.
    softmax_temperature : float, default=0.8
        Logits are divided by this before the softmax.
    average_logits : bool, default=True
        Average member logits (True) or probabilities (False).
    feature_shift, row_shift : bool, default=True
        Use feature / context-row shifts across ensemble members.
    many_class_strategy : {"nd", "ecoc", "ovr", "error"}, default="nd"
        More classes than the model's 10 outputs: decompose into base problems (see
        firepfn.many_class); "error" raises instead.
    many_class_kwargs : dict or None
        Options for ClassDecomposition (e.g. {"split": "random_pair", "n_trees": 1}).
    max_context_rows : int or None, default=None
        Fit on a stratified random subset of at most this many training rows.
    len_temp_max_ctx : int or None, default=None
        Cap the n in the cross-attention's length temperature alpha * log(n) (e.g. at the longest
        training context, 32768).
    precision : {"bf16", "fp16", "fp32"}, default="bf16"
        Autocast precision on GPU.
    device : str or None
        None picks CUDA when available.
    random_state : int, default=42
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_estimators: int = 1,
        max_features: int = 200,
        feature_selection: str = "f_classif",
        softmax_temperature: float = 0.8,
        average_logits: bool = True,
        feature_shift: bool = True,
        row_shift: bool = True,
        many_class_strategy: str = "nd",
        many_class_kwargs: Optional[dict] = None,
        max_context_rows: Optional[int] = None,
        len_temp_max_ctx: Optional[int] = None,
        precision: str = "bf16",
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.feature_selection = feature_selection
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits
        self.feature_shift = feature_shift
        self.row_shift = row_shift
        self.many_class_strategy = many_class_strategy
        self.many_class_kwargs = many_class_kwargs
        self.max_context_rows = max_context_rows
        self.len_temp_max_ctx = len_temp_max_ctx
        self.precision = precision
        self.device = device
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self, device: str):
        if self.model_path is None:
            raise ValueError("model_path is required (path to a FIRE-PFN checkpoint).")
        key = (self.model_path, device)
        if key not in _model_cache:
            # fla kernels otherwise re-autotune at every new context-size class.
            from firepfn.model.fla_autotune import patch as _patch_fla
            _patch_fla()
            from firepfn.loading import load_model
            _model_cache[key] = load_model(self.model_path, device=device)
        return _model_cache[key]

    def _autocast(self):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision)
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"precision must be 'bf16', 'fp16' or 'fp32', got {self.precision!r}")
        return torch.amp.autocast("cuda", enabled=dtype is not None and self.device_ != "cpu",
                                  dtype=dtype or torch.float16)

    def _len_temp_cap(self):
        """Set the cross-attention's len_temp_n_max for the duration of a prediction (the model
        object is shared between classifiers, so the previous value is restored)."""
        if self.len_temp_max_ctx is None:
            return contextlib.nullcontext()
        mods = [m for m in self.model_.modules() if hasattr(m, "len_temp_alpha")]

        @contextlib.contextmanager
        def _cm():
            prev = [m.len_temp_n_max for m in mods]
            for m in mods:
                m.len_temp_n_max = int(self.len_temp_max_ctx)
            try:
                yield
            finally:
                for m, v in zip(mods, prev):
                    m.len_temp_n_max = v
        return _cm()

    # ------------------------------------------------------------------ #
    #  fit
    # ------------------------------------------------------------------ #

    def fit(self, X, y):
        if self.max_context_rows is not None and len(y) > self.max_context_rows:
            from sklearn.model_selection import train_test_split
            y_arr = np.asarray(y)
            idx = np.arange(len(y_arr))
            _, counts = np.unique(y_arr, return_counts=True)
            strat = y_arr if counts.min() >= 2 and len(counts) <= self.max_context_rows else None
            idx, _ = train_test_split(idx, train_size=int(self.max_context_rows),
                                      random_state=self.random_state, stratify=strat)
            idx = np.sort(idx)
            X = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
            y = y.iloc[idx] if hasattr(y, "iloc") else y_arr[idx]

        self.device_ = self._resolve_device()
        self.model_, self.config_ = self._load_model(self.device_)
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        n_out = self.model_.decoder[-1].out_features
        X_num = np.asarray(X, dtype=np.float32)

        self.decomposition_ = None
        if self.n_classes_ > n_out:
            if self.many_class_strategy == "error":
                raise ValueError(f"{self.n_classes_} classes but the model predicts at most {n_out}; "
                                 f"set many_class_strategy to 'nd', 'ecoc' or 'ovr'.")
            from firepfn.many_class import ClassDecomposition
            base = sklearn.base.clone(self).set_params(many_class_strategy="error")
            self.decomposition_ = ClassDecomposition(
                base, strategy=self.many_class_strategy, max_classes=n_out,
                random_state=self.random_state, **(self.many_class_kwargs or {})).fit(X_num, y_enc)
            return self

        from firepfn.preprocessing import make_preprocessing_pipeline
        self.pipeline_ = make_preprocessing_pipeline(max_features=self.max_features,
                                                     feature_selection=self.feature_selection,
                                                     random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_train = self.pipeline_.fit_transform(X_num, y_enc)
        self._build_context_caches(torch.tensor(X_train, dtype=torch.float32),
                                   torch.tensor(y_enc, dtype=torch.float32))
        return self

    def _build_context_caches(self, X_train: torch.Tensor, y_train: torch.Tensor):
        """Encode the labelled rows once per ensemble member."""
        from firepfn.ensemble import apply_ensemble_member, make_ensemble_configurations
        from firepfn.model.stream_infer import stream_ctx_rows
        dev = self.device_
        n_train = X_train.shape[0]
        # Long contexts: build each member's input on the host and move only that to the GPU.
        thr = stream_ctx_rows()
        member_dev = "cpu" if thr > 0 and n_train > thr else dev
        xs = X_train.unsqueeze(1).to(member_dev)                           # (N, 1, H)
        ys = y_train.unsqueeze(1).to(member_dev)                           # (N, 1)
        self.cache_num_classes_ = len(torch.unique(ys))
        self.ensemble_configs_ = make_ensemble_configurations(
            xs.shape[2], self.cache_num_classes_, n_train, self.n_estimators,
            self.feature_shift, self.row_shift, self.random_state)
        self.model_.to(dev).eval()
        # Members share every shape, so several of them run as one batch of tables; a group's
        # context rows stay within FIREPFN_MEMBER_BATCH_ROWS (FIREPFN_MEMBER_BATCH caps the group size).
        E = len(self.ensemble_configs_)
        g = 1 if member_dev == "cpu" else max(1, min(E, _member_batch_rows() // max(n_train, 1)))
        cap = int(os.environ.get("FIREPFN_MEMBER_BATCH", 0))
        if cap > 0:
            g = min(g, cap)
        self.cache_groups_ = [list(range(i, min(E, i + g))) for i in range(0, E, g)]
        caches = []
        with torch.inference_mode(), self._autocast():
            for grp in self.cache_groups_:
                members = [apply_ensemble_member(xs, ys, self.ensemble_configs_[j], n_train,
                                                 self.cache_num_classes_) for j in grp]
                x_ = torch.cat([m[0] for m in members], dim=1).to(dev)       # (N, g, H)
                y_ = torch.cat([m[1] for m in members], dim=1).to(dev)       # (N, g)
                del members
                caches.append(self.model_.build_context_cache(x_, y_))
                del x_, y_
        self.context_caches_ = caches

    # ------------------------------------------------------------------ #
    #  predict
    # ------------------------------------------------------------------ #

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self)
        X_num = np.asarray(X, dtype=np.float32)
        if self.decomposition_ is not None:
            return self.decomposition_.predict_proba(X_num)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_test = self.pipeline_.transform(X_num)
        with self._len_temp_cap():
            return self._predict_proba_cached(X_test)

    def _predict_proba_cached(self, X_test: np.ndarray) -> np.ndarray:
        dev = self.device_
        xq = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(dev)   # (M, 1, H)
        n_cls = self.cache_num_classes_
        cls_idx = torch.arange(n_cls, device=dev)
        total = None
        with torch.inference_mode(), self._autocast():
            for grp, cache in zip(self.cache_groups_, self.context_caches_):
                xs_, shifts = [], []
                for j in grp:
                    class_shift, feature_shift, _ = self.ensemble_configs_[j]
                    fs = int(feature_shift)
                    xs_.append(torch.cat([xq[..., fs:], xq[..., :fs]], dim=-1))
                    shifts.append(int(class_shift))
                x_ = torch.cat(xs_, dim=1)                                   # (M, g, H)
                del xs_
                out = self.model_.predict_from_cache(cache, x_)             # (M, g, n_out)
                out = out[:, :, :n_cls].float() / self.softmax_temperature
                # undo each member's class rotation: new[c] = out[(c + cs) % n_cls]
                idx = (cls_idx[None, :] + torch.tensor(shifts, device=dev)[:, None]) % n_cls
                out = out.gather(2, idx.unsqueeze(0).expand(out.shape[0], -1, -1))
                if not self.average_logits:
                    out = torch.nn.functional.softmax(out, dim=-1)
                out = out.sum(dim=1, keepdim=True)                           # (M, 1, n_cls)
                total = out if total is None else total + out
        out = total / len(self.ensemble_configs_)
        if self.average_logits:
            out = torch.nn.functional.softmax(out, dim=-1)
        return out.squeeze(1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
