# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""DataFrame input for FIRE-PFN: encoding of non-numeric columns.

FIREPFNClassifier takes numeric arrays. Real tables come as pandas DataFrames with categorical,
string, boolean or nullable columns. Two wrappers turn them into numbers:

- ``OrdinalEncodedClassifier`` ordinal-encodes every non-numeric column (categories in sorted
  order, unseen categories -> -1, missing stays NaN; FIRE-PFN handles missing values itself) and
  maps predictions back to the original labels.
- ``TargetEncodedClassifier`` first replaces high-cardinality categorical columns (more than
  ``min_levels`` distinct training values, default 500) by their target encoding. Ordinal codes
  of such columns carry almost no signal; their target encoding does. Date/time-like and
  entity-ID-like columns are not target-encoded (see the class docstring).

``make_dataframe_classifier`` stacks both, as used in the evaluation::

    from firepfn import FIREPFNClassifier
    from firepfn.encoding import make_dataframe_classifier
    clf = make_dataframe_classifier(FIREPFNClassifier(model_path="fire-pfn.ckpt"))
    clf.fit(X_train_df, y_train).predict_proba(X_test_df)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, TargetEncoder
from sklearn.utils.validation import check_is_fitted

_NA = "__NA__"


def _as_encoder_input(df: pd.DataFrame) -> pd.DataFrame:
    """Object frame with np.nan for missing values: pandas' string / nullable dtypes use pd.NA,
    which OrdinalEncoder cannot sort against str."""
    df = df.astype(object)
    return df.where(df.notna(), np.nan)


def _as_str(df: pd.DataFrame) -> pd.DataFrame:
    """String frame for TargetEncoder; missing is its own level."""
    df = df.astype(object)
    return df.where(df.notna(), _NA).astype(str)


def _looks_datetime(s: pd.Series, n: int = 200) -> bool:
    """At least 95% of (up to n sampled) non-numeric-looking values parse as date/time."""
    v = s.dropna().astype(str)
    v = v.sample(min(n, len(v)), random_state=0) if len(v) else v
    v = v[~v.str.fullmatch(r"[+-]?\d+(\.\d+)?")]  # plain numbers are not dates
    if len(v) < 10:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = pd.to_datetime(v, errors="coerce", format="mixed").notna().mean()
    return ok >= 0.95


def _id_lift(s: pd.Series, y, min_rows: float | None = None) -> tuple[float, float]:
    """(rows per level, lift of within-level label purity over the majority rate).

    Purity is the share of rows (in levels seen at least twice) carrying their level's majority
    label; lift = (purity - majority rate) / (1 - majority rate). Missing values form their own
    level. With min_rows, the lift is not computed (returned as 0.0) when there are fewer rows per
    level, since such a column cannot be flagged anyway.
    """
    codes, uniq = pd.factorize(pd.Series(s, copy=False), use_na_sentinel=False)
    n, n_lev = len(codes), max(len(uniq), 1)
    rows_per_level = n / n_lev
    if n == 0 or (min_rows is not None and rows_per_level < min_rows):
        return rows_per_level, 0.0
    yc, ylev = pd.factorize(pd.Series(np.asarray(y)).astype(str), use_na_sentinel=False)
    k = max(len(ylev), 1)
    rep = np.bincount(codes, minlength=n_lev)[codes] >= 2       # rows of levels seen >= 2 times
    n_rep = int(rep.sum())
    if not n_rep:
        return rows_per_level, 0.0
    joint = codes[rep].astype(np.int64) * k + yc[rep]
    u, c = np.unique(joint, return_counts=True)                  # sorted by level, then label
    lev = u // k
    starts = np.flatnonzero(np.r_[True, lev[1:] != lev[:-1]])
    purity = np.maximum.reduceat(c, starts).sum() / n_rep        # majority label count per level
    maj = np.bincount(yc).max() / n
    return rows_per_level, (purity - maj) / max(1.0 - maj, 1e-12)


class OrdinalEncodedClassifier(BaseEstimator, ClassifierMixin):
    """Ordinal-encode the non-numeric columns of a DataFrame, then fit / predict `estimator`.

    `classes_` holds the original labels in `predict_proba` column order.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        self.cat_cols_ = X.select_dtypes(exclude="number").columns.tolist()
        if self.cat_cols_:
            self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                           encoded_missing_value=np.nan)
            X[self.cat_cols_] = self.encoder_.fit_transform(_as_encoder_input(X[self.cat_cols_]))
        else:
            self.encoder_ = None
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.estimator_ = clone(self.estimator).fit(X.values, y_enc)
        self.classes_ = self.label_encoder_.classes_
        return self

    def _transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        if self.encoder_ is not None:
            X[self.cat_cols_] = self.encoder_.transform(_as_encoder_input(X[self.cat_cols_]))
        return X.values

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        pred = np.asarray(self.estimator_.predict(self._transform(X))).astype(int)
        return self.label_encoder_.inverse_transform(pred)

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._transform(X))


class TargetEncodedClassifier(BaseEstimator, ClassifierMixin):
    """Target-encode high-cardinality categorical columns, then fit / predict `estimator`.

    Non-numeric columns with more than `min_levels` distinct training values are dropped and
    sklearn ``TargetEncoder`` outputs are appended at the end (binary: one column, multiclass:
    one column per class). Training rows get cross-fitted (out-of-fold, `cv` folds) encodings,
    so a context row's label does not leak into its own features; test rows use the encoder fit
    on all training rows. Missing is its own level; unseen levels map to the smoothed prior.
    Other columns pass through unchanged (wrap an ``OrdinalEncodedClassifier`` to encode them).

    skip_datetime: never target-encode date/time-like string columns. Under temporal splits their
    test values are all unseen, while their sorted ordinal codes keep the time order.

    skip_id_like (ID guard): never target-encode entity-ID-like columns, judged on the training
    data only: levels repeat (at least `id_min_rows` rows per level on average) and the label is
    (nearly) constant within each repeated level (purity lift >= `id_lift`, see ``_id_lift``).
    Under grouped splits such IDs are never seen at test time, but their out-of-fold encoding in
    the context is almost the label. They stay ordinal-encoded.
    """

    def __init__(self, estimator, min_levels: int = 500, skip_datetime: bool = True,
                 skip_id_like: bool = True, id_lift: float = 0.8, id_min_rows: float = 2.0,
                 cv: int = 5, random_state: int = 0):
        self.estimator = estimator
        self.min_levels = min_levels
        self.skip_datetime = skip_datetime
        self.skip_id_like = skip_id_like
        self.id_lift = id_lift
        self.id_min_rows = id_min_rows
        self.cv = cv
        self.random_state = random_state

    def _is_id_like(self, s, y) -> bool:
        rows_per_level, lift = _id_lift(s, y, min_rows=self.id_min_rows)
        return rows_per_level >= self.id_min_rows and lift >= self.id_lift

    def fit(self, X, y):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        cat = X.select_dtypes(exclude="number").columns
        cols = [c for c in cat if X[c].nunique(dropna=True) > self.min_levels]
        if self.skip_datetime:
            cols = [c for c in cols if not _looks_datetime(X[c])]
        if self.skip_id_like:
            cols = [c for c in cols if not self._is_id_like(X[c], y)]
        self.te_cols_ = cols
        if cols:
            self.encoder_ = TargetEncoder(target_type="auto", smooth="auto", cv=self.cv,
                                          shuffle=True, random_state=self.random_state)
            Xt = self._replace(X, self.encoder_.fit_transform(_as_str(X[cols]), np.asarray(y)))
        else:
            self.encoder_ = None
            Xt = X
        self.estimator_ = clone(self.estimator).fit(Xt, y)
        self.classes_ = self.estimator_.classes_
        return self

    def _replace(self, X, Z):
        names = [f"__te{i}" for i in range(Z.shape[1])]
        te = pd.DataFrame(np.asarray(Z, dtype=np.float64), columns=names, index=X.index)
        return pd.concat([X.drop(columns=self.te_cols_), te], axis=1)

    def _transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        if self.encoder_ is None:
            return X
        return self._replace(X, self.encoder_.transform(_as_str(X[self.te_cols_])))

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(self._transform(X))

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._transform(X))


def make_dataframe_classifier(estimator, target_encode_min_levels: int | None = 500,
                              skip_datetime: bool = True, skip_id_like: bool = True):
    """DataFrame classifier around a numeric `estimator`: target encoding of categoricals with
    more than `target_encode_min_levels` levels (None: off; date/time-like and, with
    `skip_id_like`, entity-ID-like columns excepted), ordinal encoding of the rest."""
    m = OrdinalEncodedClassifier(estimator)
    if target_encode_min_levels is not None:
        m = TargetEncodedClassifier(m, min_levels=target_encode_min_levels,
                                    skip_datetime=skip_datetime, skip_id_like=skip_id_like)
    return m
