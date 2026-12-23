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
* Every training row is context by default (``max_context_rows=None``); the encoder's and the
  heads' log(n) attention temperatures are capped (``encoder_temp_cap``, ``head_temp_cap``) so that
  contexts far beyond the training range do not over-sharpen them. With an int
  ``max_context_rows``, larger training sets are subsampled per member (``context_sampling``):
  "stratified" gives every member its own subset with the same share of each of 20
  target-quantile strata, the members' subsets rotated through the strata so they overlap as little
  as possible; "random" uses one shared uniform subset.
* Every member encodes its context once in ``fit``; ``predict*`` maps each member's quantiles back
  to the original units (exp for log, reversed tau grid for -y) and averages the members' quantile
  curves (their L2-Wasserstein barycenter, still monotone).
* ``predict`` returns the mean of the averaged predictive distribution: the trapezoidal integral of
  the quantile curve over tau in [0, 1], with constant extrapolation on [0, 0.001] and
  [0.999, 1]; ``predict(X, output="median")`` the median. Member averaging, the inverse target
  transforms and the mean run in float64, on the GPU with CUDA (only the requested outputs are
  copied back) and on the CPU with MPS, which has no float64.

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


def _quantile_curve_mean_torch(q: torch.Tensor) -> torch.Tensor:
    """quantile_curve_mean on a float64 tensor (..., 999) with the uniform TAUS grid."""
    h = 1.0 / (NUM_QUANTILES + 1)
    inner = h * (q[..., 1:-1].sum(-1) + 0.5 * (q[..., 0] + q[..., -1]))
    return inner + TAUS[0] * q[..., 0] + (1.0 - TAUS[-1]) * q[..., -1]


def _interp_weights(quantiles: np.ndarray):
    """Indices and weights of linear interpolation at ``quantiles`` on TAUS (as np.interp,
    constant beyond the ends)."""
    t = np.clip(np.asarray(quantiles, dtype=np.float64), TAUS[0], TAUS[-1])
    hi = np.clip(np.searchsorted(TAUS, t, side="right"), 1, NUM_QUANTILES - 1)
    lo = hi - 1
    w = (t - TAUS[lo]) / (TAUS[hi] - TAUS[lo])
    return lo, hi, w


def _stratified_subsets(y: np.ndarray, n: int, n_members: int, random_state, n_bins: int = 20):
    """Per-member target-quantile-stratified row subsets of size <= n (sorted indices): each of
    ``n_bins`` quantile strata contributes its share of n, taken as a window of a shuffled stratum
    that moves on by its share from one member to the next, so members overlap as little as possible."""
    rng = np.random.default_rng(random_state)
    order = np.argsort(y, kind="mergesort")
    pools = [rng.permutation(s) for s in np.array_split(order, n_bins)]
    takes = [max(1, int(round(len(p) * n / len(y)))) for p in pools]
    out = []
    for m in range(n_members):
        parts = []
        for pool, k in zip(pools, takes):
            L = len(pool)
            parts.append(pool[((m * k) % L + np.arange(min(k, L))) % L])
        out.append(np.sort(np.concatenate(parts))[:n])
    return out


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
    max_features : int, default=200
        Feature budget: wider tables are reduced to this many columns by ``feature_selection``;
        also the reference of the feature-count scaling. The model was trained on <= 100 features,
        but keeping more columns helps on wide tables (500 vs 100: never worse, up to -20% RMSE on
        TabArena/BeyondArena Lite regression tasks; 2026-12 ablation).
    feature_selection : str, default="random"
        See firepfn.preprocessing.make_preprocessing_pipeline (only the unsupervised choices
        "random" and "none" apply to regression).
    max_context_rows : int or None, default=None
        None uses every training row as context (linear cost; above 262,144 rows in the
        memory-bounded streaming mode). An int fits each member on at most this many training rows
        (subsets seeded by ``random_state``; cheaper, but less accurate on large training sets).
    context_sampling : {"stratified", "random"}, default="stratified"
        Only with an int ``max_context_rows``: how the subsets are drawn: "stratified" = one subset per member,
        stratified on target quantiles (never worse and slightly better than "random" in the 2026-12
        TabArena/BeyondArena Lite ablation); "random" = one uniform subset shared by all members.
    encoder_temp_cap : int or None, default=100_000
        Context length n at which the encoder's log(n) attention temperature (the column summaries'
        LogScale) stops growing: log(min(n, cap)). Without a cap the temperature over-sharpens on
        contexts far beyond the training range and accuracy degrades (firepfn.model.ctx_caps).
        Only contexts of more than ``encoder_temp_cap`` rows are affected; None = no cap.
    head_temp_cap : int or None, default=200_000
        The same for the length temperatures of the cross-attention and of the target retrieval;
        None = no cap.
    query_chunk : int, default=8192
        Query rows per forward pass.
    precision : {"bf16", "fp16", "fp32"} or None, default=None
        Autocast precision on GPU. None picks "bf16" with CUDA and "fp32" with MPS, where bf16 is
        not faster.
    device : str or None
        None picks CUDA, then Apple MPS, then the CPU, whichever is available first.
    random_state : int, default=0
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_estimators: int = 2,
        log_skew: Optional[float] = 2.0,
        max_features: int = 200,
        feature_selection: str = "random",
        max_context_rows: Optional[int] = None,
        context_sampling: str = "stratified",
        encoder_temp_cap: Optional[int] = 100_000,
        head_temp_cap: Optional[int] = 200_000,
        query_chunk: int = 8192,
        precision: Optional[str] = None,
        device: Optional[str] = None,
        random_state: int = 0,
    ):
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.log_skew = log_skew
        self.max_features = max_features
        self.feature_selection = feature_selection
        self.max_context_rows = max_context_rows
        self.context_sampling = context_sampling
        self.encoder_temp_cap = encoder_temp_cap
        self.head_temp_cap = head_temp_cap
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
        kind = torch.device(self.device_).type
        precision = self.precision or ("bf16" if kind == "cuda" else "fp32")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
        if precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"precision must be 'bf16', 'fp16' or 'fp32', got {self.precision!r}")
        return torch.amp.autocast(kind, enabled=dtype is not None and kind != "cpu",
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

    def _inverse_quantiles_torch(self, kind: str, q: torch.Tensor) -> torch.Tensor:
        """_inverse_quantiles on a float64 tensor (M, 999)."""
        if kind == "log":
            lo, hi = self.y_min_, self.y_max_
            return torch.exp(q.clamp(-700, 700)).clamp(max(lo - (hi - lo), 0.0), hi + (hi - lo))
        if kind == "flip":
            return -q.flip(-1)
        return q

    def _inverse_quantiles(self, kind: str, q: np.ndarray) -> np.ndarray:
        """q (M, 999) in the member's target space -> original units, ascending in tau."""
        if kind == "log":
            lo, hi = self.y_min_, self.y_max_
            return np.clip(np.exp(np.clip(q, -700, 700)), max(lo - (hi - lo), 0.0), hi + (hi - lo))
        if kind == "flip":
            return -q[:, ::-1]
        return q

    def _resolve_device(self) -> str:
        if self.device:
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    # ------------------------------------------------------------------ #
    #  warm-up
    # ------------------------------------------------------------------ #

    def warmup(self, *, force: bool = False) -> dict:
        """Prepare this process for fits with these settings, without seeing any data: load the
        regression network (kept per process) and, on a GPU without shipped kernel configurations,
        autotune every Triton kernel key a fit can reach (firepfn.model.kernel_sweep). The first fit
        does the same on its own; calling this first keeps the cost out of it. ``force`` sweeps even
        when the GPU has a shipped table or the machine's table is already covered.

        Returns a report: ``device``, ``sweep`` (None when nothing had to be tuned) and
        ``seconds``."""
        import time

        from firepfn.model import kernel_sweep

        t0 = time.perf_counter()
        device = self._resolve_device()
        self._load_model(device)
        rep = None
        if str(device).startswith("cuda"):
            rep = (kernel_sweep.sweep(self, device) if force
                   else kernel_sweep.ensure(self, device))
        return {"device": device, "sweep": rep, "seconds": time.perf_counter() - t0}

    # ------------------------------------------------------------------ #
    #  fit / predict
    # ------------------------------------------------------------------ #

    def _temp_caps(self):
        """The log(n) temperature caps active during fit / predict (firepfn.model.ctx_caps)."""
        from firepfn.model import ctx_caps
        return ctx_caps.use(self.encoder_temp_cap, self.head_temp_cap)

    def fit(self, X, y):
        with self._temp_caps():
            return self._fit(X, y)

    def _fit(self, X, y):
        self.device_ = self._resolve_device()
        self.model_, self.config_ = self._load_model(self.device_)
        if str(self.device_).startswith("cuda"):
            # GPU without shipped kernel configurations: autotune every reachable key now, once
            # (firepfn.model.kernel_sweep), not shape by shape in later fits.
            from firepfn.model import kernel_sweep
            kernel_sweep.ensure(self, self.device_)
        X = self._encode_frame(X, fit=True)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        if len(y) == 0:
            raise ValueError("no finite training targets")
        n_members = max(int(self.n_estimators), 1)
        if self.context_sampling not in ("stratified", "random"):
            raise ValueError(f"context_sampling must be 'stratified' or 'random', got {self.context_sampling!r}")
        rows = [None] * n_members                          # None = every training row
        if self.max_context_rows is not None and len(y) > self.max_context_rows:
            cap = int(self.max_context_rows)
            if self.context_sampling == "stratified":
                rows = _stratified_subsets(y, cap, n_members, self.random_state)
            else:
                rows = [np.random.default_rng(self.random_state).choice(len(y), cap, replace=False)] * n_members
        # Target statistics and the preprocessing fit come from member 0's rows.
        y0 = y if rows[0] is None else y[rows[0]]
        self.y_min_, self.y_max_ = float(y0.min()), float(y0.max())
        self.skew_ = _skewness(y0)
        use_log = self.log_skew is not None and self.y_min_ > 0 and self.skew_ >= self.log_skew
        second = "log" if use_log else "flip"

        from firepfn.preprocessing import make_preprocessing_pipeline
        self.pipeline_ = make_preprocessing_pipeline(max_features=self.max_features,
                                                     feature_selection=self.feature_selection,
                                                     random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_proc = self.pipeline_.fit_transform(X if rows[0] is None else X[rows[0]])
        n_feat = X_proc.shape[1]

        # Members: (target transform, circular feature shift).
        rng = np.random.default_rng(self.random_state)
        shifts = [0] + list(rng.permutation(np.arange(1, max(n_feat, 2)))[:n_members])
        kinds = ["identity", second]
        self.members_ = [(kinds[m % 2], int(shifts[m // 2]) % max(n_feat, 1)) for m in range(n_members)]

        dev = self.device_
        xs = torch.tensor(X_proc, dtype=torch.float32, device=dev).unsqueeze(1)   # (N, 1, H)
        self.caches_, self.norm_ = [], []
        self.model_.to(dev).eval()
        with torch.inference_mode(), self._autocast():
            for m, (kind, shift) in enumerate(self.members_):
                ym = y if rows[m] is None else y[rows[m]]
                if m > 0 and rows[m] is not rows[0]:       # own subset: its own processed rows
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        xp = np.ascontiguousarray(self.pipeline_.transform(X[rows[m]]))
                    xs = torch.tensor(xp, dtype=torch.float32, device=dev).unsqueeze(1)
                t = self._forward_target(kind, ym)
                mean, scale = float(t.mean()), max(float(t.std()), 1e-6)
                z = torch.tensor((t - mean) / scale, dtype=torch.float32, device=dev).unsqueeze(1)
                x_ = torch.cat([xs[..., shift:], xs[..., :shift]], dim=-1)
                self.caches_.append(self.model_.build_context_cache(x_, z))
                self.norm_.append((mean, scale))
        return self

    def _reduce(self, X, reduce) -> np.ndarray:
        """``reduce`` applied on the GPU to every chunk's averaged member quantile curves
        (m, 999) float64 in original units; the results are copied back and concatenated."""
        check_is_fitted(self, "caches_")
        with self._temp_caps():
            return self._reduce_capped(X, reduce)

    def _reduce_capped(self, X, reduce) -> np.ndarray:
        X = self._encode_frame(X, fit=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_proc = self.pipeline_.transform(X)
        dev = self.device_
        parts = []
        with torch.inference_mode(), self._autocast():
            for s in range(0, X_proc.shape[0], self.query_chunk):
                xq = torch.tensor(X_proc[s:s + self.query_chunk], dtype=torch.float32, device=dev).unsqueeze(1)
                acc = None
                for (kind, shift), cache, (mean, scale) in zip(self.members_, self.caches_, self.norm_):
                    x_ = torch.cat([xq[..., shift:], xq[..., :shift]], dim=-1)
                    qz = self.model_.predict_from_cache(cache, x_)[:, 0]                    # (m, 999)
                    qz = (qz.cpu() if qz.device.type == "mps" else qz).double()    # MPS has no float64
                    q = self._inverse_quantiles_torch(kind, qz.mul_(scale).add_(mean))
                    acc = q if acc is None else acc.add_(q)
                parts.append(reduce(acc.div_(len(self.members_))).cpu().numpy())
        if not parts:
            return reduce(torch.zeros((0, NUM_QUANTILES), dtype=torch.float64)).numpy()
        return np.concatenate(parts)

    def _quantile_curves(self, X) -> np.ndarray:
        """Averaged member quantile curves (M, 999) in original units."""
        return self._reduce(X, lambda q: q)

    def predict_quantiles(self, X, quantiles=None) -> np.ndarray:
        """Quantiles of the predictive distribution: (M, 999) at TAUS (tau = 0.001 ... 0.999), or
        (M, len(quantiles)) linearly interpolated at the given levels."""
        if quantiles is None:
            return self._quantile_curves(X)
        lo, hi, w = _interp_weights(quantiles)

        def interp(q):
            wt = torch.as_tensor(w, dtype=q.dtype, device=q.device)
            a = q[:, torch.as_tensor(lo, device=q.device)]
            b = q[:, torch.as_tensor(hi, device=q.device)]
            return a + wt * (b - a)
        return self._reduce(X, interp)

    def predict(self, X, output: str = "mean") -> np.ndarray:
        """Point predictions: the predictive mean (``output="mean"``) or median (``"median"``)."""
        if output == "mean":
            return self._reduce(X, _quantile_curve_mean_torch)
        if output == "median":
            return self._reduce(X, lambda q: q[:, NUM_QUANTILES // 2])      # tau = 0.5
        raise ValueError(f"output must be 'mean' or 'median', got {output!r}")
