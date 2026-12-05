# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""CPU smoke tests: package metadata, public API and the estimator wrappers that do not need
the CUDA/Triton kernels (the base model is replaced by a scikit-learn classifier)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import firepfn
from firepfn.encoding import make_dataframe_classifier
from firepfn.many_class import ClassDecomposition


def test_version_and_public_api():
    assert isinstance(firepfn.__version__, str) and firepfn.__version__
    assert "FirePFNClassifier" in firepfn.__all__
    assert firepfn.FirePFNClassifier is not None


def test_estimators_are_sklearn_classifiers():
    # Mixins must precede BaseEstimator, or scikit-learn >= 1.6 does not see a classifier
    # (scorers like "roc_auc" then get the full proba matrix, cv=int does not stratify).
    from sklearn.base import is_classifier

    clf = firepfn.FirePFNClassifier()
    assert is_classifier(clf)
    assert is_classifier(make_dataframe_classifier(clf))
    assert is_classifier(ClassDecomposition(LogisticRegression()))


@pytest.mark.parametrize("strategy", ["ecoc", "ovr"])
def test_class_decomposition_many_classes(strategy):
    rng = np.random.default_rng(0)
    n_classes, n = 15, 600
    centers = rng.normal(scale=4.0, size=(n_classes, 5))
    y = rng.integers(0, n_classes, size=n)
    X = centers[y] + rng.normal(size=(n, 5))

    clf = ClassDecomposition(LogisticRegression(max_iter=500), strategy=strategy, max_classes=10)
    clf.fit(X, y)
    proba = clf.predict_proba(X)

    assert proba.shape == (n, n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert (clf.predict(X) == y).mean() > 0.8


def test_dataframe_classifier_encodes_categoricals():
    rng = np.random.default_rng(0)
    n = 400
    color = rng.choice(["red", "green", "blue"], size=n)
    num = rng.normal(size=n)
    y = ((color == "red") ^ (num > 0)).astype(int)
    df = pd.DataFrame({"color": color, "num": num})
    df.loc[::17, "color"] = None  # missing values

    # missing values reach the base model as NaN (FirePFN handles them natively)
    clf = make_dataframe_classifier(HistGradientBoostingClassifier(max_iter=20))
    clf.fit(df, y)
    proba = clf.predict_proba(df)

    assert proba.shape == (n, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_dataframe_classifier_category_column_without_categories():
    # a category-dtype column with no categories holds only missing values
    rng = np.random.default_rng(0)
    n = 200
    num = rng.normal(size=n)
    y = (num > 0).astype(int)
    df = pd.DataFrame({
        "empty": pd.Categorical([None] * n, categories=[]),
        "color": pd.Categorical(rng.choice(["red", "blue"], size=n)),
        "num": num,
    })

    # the encoder alone is under test; FirePFN takes the all-NaN column it emits as is
    clf = make_dataframe_classifier(DummyClassifier(strategy="prior"))
    clf.fit(df, y)
    proba = clf.predict_proba(df)

    assert proba.shape == (n, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
