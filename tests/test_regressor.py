# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Tests of FirePFNRegressor.

The first group runs everywhere (CPU, no weights). The tests marked ``gpu`` fit the released
regression model and are skipped unless a GPU (CUDA or Apple MPS) and the checkpoint (downloaded from
the Hugging Face Hub, or ``FIREPFN_REGRESSOR_MODEL_PATH``) are available.
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm
from sklearn.base import clone, is_regressor
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

from firepfn import FirePFNRegressor, loading
from firepfn.regressor import TAUS, _skewness, quantile_curve_mean


# --------------------------------------------------------------------------------------------- #
#  CPU: no model weights needed
# --------------------------------------------------------------------------------------------- #

def test_is_sklearn_regressor_and_clones():
    reg = FirePFNRegressor(n_estimators=3)
    assert is_regressor(reg)
    params = clone(reg).get_params()
    assert params["model_path"] is None and params["n_estimators"] == 3


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        FirePFNRegressor().predict(np.zeros((2, 3)))


def test_long_context_defaults_and_clone():
    params = FirePFNRegressor().get_params()
    assert params["max_context_rows"] is None
    assert params["encoder_temp_cap"] == 100_000 and params["head_temp_cap"] == 200_000
    params = clone(FirePFNRegressor(encoder_temp_cap=4096, head_temp_cap=None)).get_params()
    assert params["encoder_temp_cap"] == 4096 and params["head_temp_cap"] is None


def test_default_regressor_path(monkeypatch, tmp_path):
    ckpt = tmp_path / "local.ckpt"
    monkeypatch.setenv("FIREPFN_REGRESSOR_MODEL_PATH", str(ckpt))
    assert loading.default_regressor_path() == str(ckpt)

    calls = []
    monkeypatch.delenv("FIREPFN_REGRESSOR_MODEL_PATH")
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        hf_hub_download=lambda repo_id, filename, revision: calls.append((repo_id, filename, revision)) or "/c/r.ckpt"))
    assert loading.default_regressor_path() == "/c/r.ckpt"
    assert calls == [("LUHAI/FirePFN", "fire-pfn-regressor.ckpt", loading.HF_REGRESSOR_REVISION)]
    assert loading.HF_REGRESSOR_REVISION, "the regressor download should be pinned to a Hub commit"


def test_quantile_curve_mean():
    # quantile function of N(3, 2^2): mean 3 (the clipped tails are symmetric)
    q = 3.0 + 2.0 * norm.ppf(TAUS)
    assert abs(quantile_curve_mean(q) - 3.0) < 1e-6
    # exponential(1): mean 1, the truncated upper tail costs ~ (1 - 0.999) * (1 + ln 1000) / 1
    q = -np.log1p(-TAUS)
    assert abs(quantile_curve_mean(q) - 1.0) < 0.01


def test_skewness_matches_pandas():
    y = np.random.default_rng(0).lognormal(size=500)
    assert abs(_skewness(y) - pd.Series(y).skew()) < 1e-10


# --------------------------------------------------------------------------------------------- #
#  GPU: the released regression model
# --------------------------------------------------------------------------------------------- #

def gpu(test):
    available = torch.cuda.is_available() or torch.backends.mps.is_available()
    test = pytest.mark.skipif(not available, reason="needs a CUDA or MPS GPU")(test)
    return pytest.mark.gpu(test)


@pytest.fixture(scope="module")
def model_path():
    try:
        return loading.default_regressor_path()
    except Exception as e:  # no internet / Hub unreachable / not uploaded yet
        pytest.skip(f"FirePFN regression checkpoint not available: {e}")


@gpu
def test_temperature_caps_reach_the_model(model_path):
    X, y = make_friedman1(n_samples=900, random_state=0)
    Xq = X[:100]

    def pred(enc, head):
        return FirePFNRegressor(model_path=model_path, n_estimators=1, encoder_temp_cap=enc,
                                head_temp_cap=head).fit(X, y).predict(Xq)

    base = pred(None, None)
    np.testing.assert_allclose(pred(10**6, 10**6), base, rtol=1e-3, atol=1e-3 * np.std(y))
    assert np.abs(pred(16, None) - base).max() > 1e-3 * np.std(y)      # encoder temperature
    assert np.abs(pred(None, 16) - base).max() > 1e-3 * np.std(y)      # cross-attention + retrieval


@gpu
def test_diabetes(model_path):
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
    reg = FirePFNRegressor(model_path=model_path).fit(X_tr, y_tr)
    q = reg.predict_quantiles(X_te)
    assert q.shape == (len(X_te), 999) and np.isfinite(q).all()
    assert (np.diff(q, axis=1) >= 0).all()
    assert reg.score(X_te, y_te) > 0.3
    q3 = reg.predict_quantiles(X_te, [0.1, 0.5, 0.9])
    np.testing.assert_allclose(q3[:, 1], reg.predict(X_te, output="median"), rtol=1e-12)
    cover = ((y_te >= q3[:, 0]) & (y_te <= q3[:, 2])).mean()
    assert 0.6 < cover < 0.97


@gpu
def test_friedman_missing_values_and_dataframe(model_path):
    X, y = make_friedman1(n_samples=1200, n_features=8, noise=0.5, random_state=0)
    X[np.random.default_rng(0).random(X.shape) < 0.05] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    df["group"] = np.where(y > np.median(y), "hi", "lo")
    df_tr, df_te, y_tr, y_te = train_test_split(df, y, random_state=0)
    reg = FirePFNRegressor(model_path=model_path).fit(df_tr, y_tr)
    assert reg.score(df_te, y_te) > 0.8


@gpu
def test_same_seed_same_predictions(model_path):
    X, y = load_diabetes(return_X_y=True)
    p1 = FirePFNRegressor(model_path=model_path, random_state=3).fit(X[:300], y[:300]).predict(X[300:])
    p2 = FirePFNRegressor(model_path=model_path, random_state=3).fit(X[:300], y[:300]).predict(X[300:])
    np.testing.assert_allclose(p1, p2, rtol=1e-6)


@gpu
def test_classifier_rejects_regression_checkpoint(model_path):
    from firepfn import FirePFNClassifier
    X, y = load_diabetes(return_X_y=True)
    with pytest.raises(ValueError, match="regression checkpoint"):
        FirePFNClassifier(model_path=model_path).fit(X, (y > np.median(y)).astype(int))
