# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""DataFrame input for FIRE-PFN: ordinal encoding of non-numeric columns.

FIREPFNClassifier takes numeric arrays. Benchmark tables come as pandas DataFrames with
categorical, string, boolean or nullable columns; this wrapper ordinal-encodes every non-numeric
column (categories in sorted order, unseen categories -> -1, missing stays NaN), passes NaN through
(FIRE-PFN handles missing values itself) and maps predictions back to the original labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted


def _as_encoder_input(df: pd.DataFrame) -> pd.DataFrame:
    """Object frame with np.nan for missing values: pandas' string / nullable dtypes use pd.NA,
    which OrdinalEncoder cannot sort against str."""
    df = df.astype(object)
    return df.where(df.notna(), np.nan)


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
