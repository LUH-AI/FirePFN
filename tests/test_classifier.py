# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Tests of FirePFNClassifier.

The first group runs everywhere (CPU, no weights). The tests marked ``gpu`` fit the released model
and are skipped unless a CUDA GPU and the checkpoint (downloaded from the Hugging Face
Hub, or ``FIREPFN_MODEL_PATH``) are available.
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

from firepfn import FirePFNClassifier
from firepfn import loading


# --------------------------------------------------------------------------------------------- #
#  CPU: no model weights needed
# --------------------------------------------------------------------------------------------- #

def test_default_model_path_uses_env_override(monkeypatch, tmp_path):
    ckpt = tmp_path / "local.ckpt"
    monkeypatch.setenv("FIREPFN_MODEL_PATH", str(ckpt))
    assert loading.default_model_path() == str(ckpt)


def test_default_model_path_downloads_pinned_release(monkeypatch):
    calls = []

    def fake_download(repo_id, filename, revision):
        calls.append((repo_id, filename, revision))
        return "/cache/fire-pfn.ckpt"

    monkeypatch.delenv("FIREPFN_MODEL_PATH", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(hf_hub_download=fake_download))
    assert loading.default_model_path() == "/cache/fire-pfn.ckpt"
    assert calls == [("LUHAI/FirePFN", "fire-pfn.ckpt", loading.HF_REVISION)]
    assert loading.HF_REVISION, "the release download should be pinned to a Hub commit"


def test_model_path_none_survives_clone():
    clf = FirePFNClassifier(n_estimators=3)
    params = clone(clf).get_params()
    assert params["model_path"] is None
    assert params["n_estimators"] == 3


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        FirePFNClassifier().predict_proba(np.zeros((2, 3)))


def test_long_context_defaults_and_clone():
    params = FirePFNClassifier().get_params()
    assert params["max_context_rows"] is None
    assert params["encoder_temp_cap"] == 65_536 and params["head_temp_cap"] == 200_000
    params = clone(FirePFNClassifier(encoder_temp_cap=None, head_temp_cap=1000)).get_params()
    assert params["encoder_temp_cap"] is None and params["head_temp_cap"] == 1000


def test_ctx_caps_use_overrides_environment(monkeypatch):
    from firepfn.model import ctx_caps

    monkeypatch.setenv("FIREPFN_ENC_LOGSCALE_CAP", "1000")
    monkeypatch.delenv("FIREPFN_LEN_TEMP_CAP", raising=False)
    assert ctx_caps.enc_logscale_cap() == 1000 and ctx_caps.len_temp_cap() is None
    with ctx_caps.use(5000, 7000):
        assert (ctx_caps.enc_logscale_cap(), ctx_caps.len_temp_cap()) == (5000, 7000)
        with ctx_caps.use(None, None):                      # an explicit None beats the environment
            assert (ctx_caps.enc_logscale_cap(), ctx_caps.len_temp_cap()) == (None, None)
        assert ctx_caps.enc_logscale_cap() == 5000
    assert ctx_caps.enc_logscale_cap() == 1000
    assert ctx_caps.cap_len(10**6, 5000) == 5000 and ctx_caps.cap_len(300, 5000) == 300
    assert ctx_caps.cap_len(10**6, None) == 10**6
    assert ctx_caps.cap_len(torch.tensor([10, 10**6]), 5000).tolist() == [10, 5000]
    for bad in (1, 2.5, True, -3):
        with pytest.raises(ValueError):
            with ctx_caps.use(bad, None):
                pass


# --------------------------------------------------------------------------------------------- #
#  GPU: the released model
# --------------------------------------------------------------------------------------------- #

# CUDA runs the vendored Triton kernels (firepfn/_vendor), Apple MPS the plain PyTorch versions.
_HAS_GPU = torch.cuda.is_available() or torch.backends.mps.is_available()


def gpu(test):
    """Mark a test as needing the GPU model; skipped without one."""
    test = pytest.mark.skipif(not _HAS_GPU, reason="needs a CUDA or MPS GPU")(test)
    return pytest.mark.gpu(test)


@pytest.fixture(scope="module")
def model_path():
    try:
        return loading.default_model_path()
    except Exception as e:  # no internet / Hub unreachable
        pytest.skip(f"FirePFN checkpoint not available: {e}")


def _check_proba(proba, n_rows, n_classes):
    assert proba.shape == (n_rows, n_classes)
    assert np.isfinite(proba).all()
    assert (proba >= 0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)


@gpu
def test_binary_breast_cancer(model_path):
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, stratify=y)
    clf = FirePFNClassifier(model_path=model_path).fit(X_tr, y_tr)

    proba = clf.predict_proba(X_te)
    _check_proba(proba, len(X_te), 2)
    np.testing.assert_array_equal(clf.predict(X_te), clf.classes_[proba.argmax(axis=1)])
    assert clf.score(X_te, y_te) > 0.9


@gpu
def test_multiclass_with_string_labels(model_path):
    X, y = load_wine(return_X_y=True)
    names = np.array(["barolo", "grignolino", "barbera"])[y]
    X_tr, X_te, y_tr, y_te = train_test_split(X, names, random_state=0, stratify=names)
    clf = FirePFNClassifier(model_path=model_path, n_estimators=1).fit(X_tr, y_tr)

    assert list(clf.classes_) == sorted(set(names))
    _check_proba(clf.predict_proba(X_te), len(X_te), 3)
    assert set(clf.predict(X_te)) <= set(names)
    assert clf.score(X_te, y_te) > 0.85


@gpu
def test_missing_values(model_path):
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(0)
    X = X.copy()
    X[rng.random(X.shape) < 0.1] = np.nan
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, stratify=y)
    clf = FirePFNClassifier(model_path=model_path, n_estimators=1).fit(X_tr, y_tr)

    _check_proba(clf.predict_proba(X_te), len(X_te), 2)
    assert clf.score(X_te, y_te) > 0.85


@gpu
def test_same_seed_same_predictions(model_path):
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, random_state=0, stratify=y)
    p1 = FirePFNClassifier(model_path=model_path, random_state=7).fit(X_tr, y_tr).predict_proba(X_te)
    p2 = FirePFNClassifier(model_path=model_path, random_state=7).fit(X_tr, y_tr).predict_proba(X_te)
    np.testing.assert_allclose(p1, p2, atol=1e-5)


def _blobs(n_classes, n=900, n_features=6, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=4.0, size=(n_classes, n_features))
    y = rng.integers(0, n_classes, size=n)
    return centers[y] + rng.normal(size=(n, n_features)), y


@gpu
@pytest.mark.parametrize("strategy", ["tree", "ecoc", "ovr"])
def test_more_than_ten_classes(model_path, strategy):
    X, y = _blobs(15)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0, stratify=y)
    clf = FirePFNClassifier(model_path=model_path, n_estimators=1,
                            many_class_strategy=strategy).fit(X_tr, y_tr)

    _check_proba(clf.predict_proba(X_te), len(X_te), 15)
    assert clf.score(X_te, y_te) > 0.8


@gpu
def test_many_class_strategy_error(model_path):
    X, y = _blobs(15)
    with pytest.raises(ValueError, match="classes"):
        FirePFNClassifier(model_path=model_path, many_class_strategy="error").fit(X, y)


@gpu
def test_max_context_rows_subsamples(model_path):
    X, y = _blobs(3, n=1200)
    clf = FirePFNClassifier(model_path=model_path, n_estimators=1, max_context_rows=300).fit(X, y)
    _check_proba(clf.predict_proba(X[:50]), 50, 3)
    assert clf.score(X, y) > 0.9


@gpu
def test_max_context_rows_disjoint_members(model_path):
    X, y = _blobs(3, n=1200)
    clf = FirePFNClassifier(model_path=model_path, n_estimators=2, max_context_rows=300).fit(X, y)
    assert len(clf.members_) == 2
    _check_proba(clf.predict_proba(X[:50]), 50, 3)
    assert clf.score(X, y) > 0.9
    shared = FirePFNClassifier(model_path=model_path, n_estimators=2, max_context_rows=300,
                               context_sampling="shared").fit(X, y)
    assert shared.members_ is None
    _check_proba(shared.predict_proba(X[:50]), 50, 3)


@gpu
def test_temperature_caps_reach_the_model(model_path):
    """Caps at or above the context size change nothing; small caps change the predictions (fit
    and predict both run under the estimator's caps)."""
    X, y = _blobs(3, n=900)
    Xq = X[:100] + 0.5

    def proba(enc, head):
        clf = FirePFNClassifier(model_path=model_path, n_estimators=1, encoder_temp_cap=enc,
                                head_temp_cap=head, random_state=0).fit(X, y)
        return clf.predict_proba(Xq)

    base = proba(None, None)
    np.testing.assert_allclose(proba(10**6, 10**6), base, atol=1e-3)
    assert np.abs(proba(16, None) - base).max() > 1e-3                 # encoder temperature
    assert np.abs(proba(None, 16) - base).max() > 1e-3                 # head temperature


def test_disjoint_parts():
    from firepfn.classifier import _disjoint_parts

    y = np.r_[np.zeros(900), np.ones(97), np.full(3, 2)].astype(int)
    parts = _disjoint_parts(y, 4, seed=0)
    assert len(parts) == 4
    for p in parts:
        assert set(y[p]) == {0, 1, 2}                              # every part holds every class
        assert abs((y[p] == 0).sum() - 225) <= 1 and abs((y[p] == 1).sum() - 24.25) <= 1
    common = np.flatnonzero(y < 2)                                  # classes with >= 4 rows: disjoint
    assert sum(np.isin(common, p).sum() for p in parts) == len(common)
    assert np.array_equal(np.sort(np.concatenate([p[y[p] < 2] for p in parts])), common)


@gpu
def test_dataframe_wrapper(model_path):
    from firepfn.encoding import make_dataframe_classifier

    rng = np.random.default_rng(0)
    n = 600
    color = rng.choice(["red", "green", "blue"], size=n)
    num = rng.normal(size=n)
    y = ((color == "red") ^ (num > 0)).astype(int)
    df = pd.DataFrame({"color": color, "num": num})
    df.loc[::17, "color"] = None
    df_tr, df_te, y_tr, y_te = train_test_split(df, y, random_state=0, stratify=y)

    clf = make_dataframe_classifier(FirePFNClassifier(model_path=model_path, n_estimators=1))
    clf.fit(df_tr, y_tr)
    _check_proba(clf.predict_proba(df_te), len(df_te), 2)
    assert clf.score(df_te, y_te) > 0.8
