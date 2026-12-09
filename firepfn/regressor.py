# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""scikit-learn regressor of FirePFN (quantile regression).

    from firepfn import FirePFNRegressor
    reg = FirePFNRegressor().fit(X_train, y_train)   # released regression weights from Hugging Face
    y_pred = reg.predict(X_test)                       # mean of the predictive distribution
    q = reg.predict_quantiles(X_test, [0.1, 0.5, 0.9])

The model predicts 999 quantiles (tau = 0.001 ... 0.999) of the context-standardized target for
every query row (firepfn.model.regression). The inference recipe follows LightPFN 1.5's regressor:

* Features go through the classifier's preprocessing pipeline (firepfn.preprocessing), by default
  with a random feature subset as the budget cap (there is no supervised selection for regression).
* Ensemble members differ in the target transform and in a circular feature shift. Member 0 fits
  y; member 1 fits log(y) when min(y) > 0 and the training targets' sample skewness is
  >= ``log_skew`` (default 2), otherwise -y. Further members repeat that pair with other feature
  shifts.
* Every member encodes its context once in ``fit``; ``predict*`` maps each member's quantiles back
  to the original units (exp for log, reversed tau grid for -y) and averages the members' quantile
  curves (their L2-Wasserstein barycenter, still monotone).
* ``predict`` returns the mean of the averaged predictive distribution: the trapezoidal integral of
  the quantile curve over tau in [0, 1], with constant extrapolation on [0, 0.001] and
  [0.999, 1]; ``predict(X, output="median")`` the median.

DataFrames are accepted: non-numeric columns are ordinal-encoded (categories in sorted order,
unseen categories -> -1, missing values stay NaN; FirePFN handles missing values itself).
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

# == firepfn.model.regression.NUM_QUANTILES (not imported here: firepfn.model loads the kernels,
# which `import firepfn` defers until a model is built)
NUM_QUANTILES = 999

TAUS = np.arange(1, NUM_QUANTILES + 1, dtype=np.float64) / (NUM_QUANTILES + 1)


def quantile_curve_mean(q: np.ndarray) -> np.ndarray:
    """Mean of the distribution whose quantile function is q (..., 999) at TAUS: trapezoid over
    [0.001, 0.999] plus constant tails on [0, 0.001] and [0.999, 1]."""
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    inner = integrate(q, TAUS, axis=-1)
    return inner + TAUS[0] * q[..., 0] + (1.0 - TAUS[-1]) * q[..., -1]


def _skewness(y: np.ndarray) -> float:
    """Adjusted Fisher-Pearson sample skewness (as pandas.Series.skew)."""
    n = len(y)
    if n < 3:
        return 0.0
    c = y - y.mean()
    m2 = np.mean(c ** 2)
    if m2 <= 0:
        return 0.0
    return float(np.sqrt(n * (n - 1)) / (n - 2) * np.mean(c ** 3) / m2 ** 1.5)


class FirePFNRegressor(RegressorMixin, BaseEstimator):
    """FirePFN regressor.

    Parameters
    ----------
    model_path : str or None, default=None
        Regression checkpoint (release or training format, see firepfn.loading). None downloads the
        released regression weights from the Hugging Face Hub (``LUHAI/FirePFN``, cached; the
        environment variable ``FIREPFN_REGRESSOR_MODEL_PATH`` points to a local file instead).
    n_estimators : int, default=2
        Ensemble members (see the module docstring). 1 = raw target only.
    log_skew : float or None, default=2.0
        Skewness threshold for the log-target member; None always uses -y.
    max_features : int, default=100
        Feature budget: wider tables are reduced to this many columns by ``feature_selection``;
        also the reference of the feature-count scaling (the model was trained on <= 100).
    feature_selection : str, default="random"
        See firepfn.preprocessing.make_preprocessing_pipeline (only the unsupervised choices
        "random" and "none" apply to regression).
    max_context_rows : int or None, default=100_000
        Fit on a random subset (seeded by ``random_state``) of at most this many training rows.
        None uses every training row.
    query_chunk : int, default=8192
        Query rows per forward pass.
    precision : {"bf16", "fp16", "fp32"}, default="bf16"
        Autocast precision on GPU.
    device : str or None
        None picks CUDA when available.
    random_state : int, default=0
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_estimators: int = 2,
        log_skew: Optional[float] = 2.0,
        max_features: int = 100,
        feature_selection: str = "random",
        max_context_rows: Optional[int] = 100_000,
        query_chunk: int = 8192,
        precision: str = "bf16",
        device: Optional[str] = None,
        random_state: int = 0,
    ):
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.log_skew = log_skew
        self.max_features = max_features
        self.feature_selection = feature_selection
        self.max_context_rows = max_context_rows
        self.query_chunk = query_chunk
        self.precision = precision
        self.device = device
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _load_model(self, device: str):
        from firepfn.classifier import _model_cache
        from firepfn.loading import default_regressor_path, load_model
        path = self.model_path if self.model_path is not None else default_regressor_path()
        key = (path, device)
        if key not in _model_cache:
            from firepfn.model.fla_autotune import patch as _patch_fla
            _patch_fla()
            _model_cache[key] = load_model(path, device=device)
        model, config = _model_cache[key]
        if not model.regression:
            raise ValueError(f"{path} is a classification checkpoint; FirePFNRegressor needs a "
                             "regression checkpoint (model config regression_head='quantiles')")
        return model, config

    def _autocast(self):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision)
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"precision must be 'bf16', 'fp16' or 'fp32', got {self.precision!r}")
        return torch.amp.autocast("cuda", enabled=dtype is not None and self.device_ != "cpu",
                                  dtype=dtype or torch.float16)

    def _encode_frame(self, X, fit: bool) -> np.ndarray:
        """DataFrames: non-numeric columns -> ordinal codes. Arrays pass through as float32."""
        import pandas as pd
        if not isinstance(X, pd.DataFrame):
            if fit:
                self.cat_cols_, self.ord_enc_ = [], None
            return np.asarray(X, dtype=np.float32)
        X = X.copy()
        if fit:
            from firepfn.encoding import _OrdinalEncoder
            self.cat_cols_ = X.select_dtypes(exclude="number").columns.tolist()
            self.ord_enc_ = _OrdinalEncoder().fit(X[self.cat_cols_]) if self.cat_cols_ else None
        if self.ord_enc_ is not None:
            X[self.cat_cols_] = self.ord_enc_.transform(X[self.cat_cols_])
        return X.to_numpy(dtype=np.float32, na_value=np.nan)

    @staticmethod
    def _forward_target(kind: str, y: np.ndarray) -> np.ndarray:
        if kind == "log":
            return np.log(y)
        if kind == "flip":
            return -y
        return y

    def _inverse_quantiles(self, kind: str, q: np.ndarray) -> np.ndarray:
        """q (M, 999) in the member's target space -> original units, ascending in tau."""
        if kind == "log":
            lo, hi = self.y_min_, self.y_max_
            return np.clip(np.exp(np.clip(q, -700, 700)), max(lo - (hi - lo), 0.0), hi + (hi - lo))
        if kind == "flip":
            return -q[:, ::-1]
        return q

    # ------------------------------------------------------------------ #
    #  fit / predict
    # ------------------------------------------------------------------ #

    def fit(self, X, y):
        self.device_ = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_, self.config_ = self._load_model(self.device_)
        X = self._encode_frame(X, fit=True)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        if len(y) == 0:
            raise ValueError("no finite training targets")
        if self.max_context_rows is not None and len(y) > self.max_context_rows:
            idx = np.random.default_rng(self.random_state).choice(len(y), int(self.max_context_rows),
                                                                  replace=False)
            X, y = X[idx], y[idx]
        self.y_min_, self.y_max_ = float(y.min()), float(y.max())
        self.skew_ = _skewness(y)
        use_log = self.log_skew is not None and self.y_min_ > 0 and self.skew_ >= self.log_skew
        second = "log" if use_log else "flip"

        from firepfn.preprocessing import make_preprocessing_pipeline
        self.pipeline_ = make_preprocessing_pipeline(max_features=self.max_features,
                                                     feature_selection=self.feature_selection,
                                                     random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_proc = self.pipeline_.fit_transform(X)
        n_feat = X_proc.shape[1]

        # Members: (target transform, circular feature shift).
        rng = np.random.default_rng(self.random_state)
        n_members = max(int(self.n_estimators), 1)
        shifts = [0] + list(rng.permutation(np.arange(1, max(n_feat, 2)))[:n_members])
        kinds = ["identity", second]
        self.members_ = [(kinds[m % 2], int(shifts[m // 2]) % max(n_feat, 1)) for m in range(n_members)]

        dev = self.device_
        xs = torch.tensor(X_proc, dtype=torch.float32, device=dev).unsqueeze(1)   # (N, 1, H)
        self.caches_, self.norm_ = [], []
        self.model_.to(dev).eval()
        with torch.inference_mode(), self._autocast():
            for kind, shift in self.members_:
                t = self._forward_target(kind, y)
                mean, scale = float(t.mean()), max(float(t.std()), 1e-6)
                z = torch.tensor((t - mean) / scale, dtype=torch.float32, device=dev).unsqueeze(1)
                x_ = torch.cat([xs[..., shift:], xs[..., :shift]], dim=-1)
                self.caches_.append(self.model_.build_context_cache(x_, z))
                self.norm_.append((mean, scale))
        return self

    def _quantile_curves(self, X) -> np.ndarray:
        """Averaged member quantile curves (M, 999) in original units."""
        check_is_fitted(self, "caches_")
        X = self._encode_frame(X, fit=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_proc = self.pipeline_.transform(X)
        dev = self.device_
        out = np.zeros((X_proc.shape[0], NUM_QUANTILES), dtype=np.float64)
        with torch.inference_mode(), self._autocast():
            for s in range(0, X_proc.shape[0], self.query_chunk):
                xq = torch.tensor(X_proc[s:s + self.query_chunk], dtype=torch.float32, device=dev).unsqueeze(1)
                acc = 0.0
                for (kind, shift), cache, (mean, scale) in zip(self.members_, self.caches_, self.norm_):
                    x_ = torch.cat([xq[..., shift:], xq[..., :shift]], dim=-1)
                    qz = self.model_.predict_from_cache(cache, x_)[:, 0].double().cpu().numpy()   # (m, 999)
                    acc = acc + self._inverse_quantiles(kind, mean + scale * qz)
                out[s:s + self.query_chunk] = acc / len(self.members_)
        return out

    def predict_quantiles(self, X, quantiles=None) -> np.ndarray:
        """Quantiles of the predictive distribution: (M, 999) at TAUS (tau = 0.001 ... 0.999), or
        (M, len(quantiles)) linearly interpolated at the given levels."""
        q = self._quantile_curves(X)
        if quantiles is None:
            return q
        quantiles = np.asarray(quantiles, dtype=np.float64)
        return np.stack([np.interp(quantiles, TAUS, row) for row in q])

    def predict(self, X, output: str = "mean") -> np.ndarray:
        """Point predictions: the predictive mean (``output="mean"``) or median (``"median"``)."""
        q = self._quantile_curves(X)
        if output == "mean":
            return quantile_curve_mean(q)
        if output == "median":
            return q[:, NUM_QUANTILES // 2]                              # tau = 0.5
        raise ValueError(f"output must be 'mean' or 'median', got {output!r}")
