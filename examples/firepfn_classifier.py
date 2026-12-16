# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
# %% [markdown]
# # Using `FirePFNClassifier`
#
# FirePFN is a tabular foundation model: it does not train on your data. `fit` stores the
# training rows as context, and `predict_proba` classifies the test rows with one forward pass
# through the pretrained model. `FirePFNClassifier` is a scikit-learn estimator, so it works with
# `cross_val_score`, pipelines, etc.
#
# Requirements: a CUDA GPU, `mamba-ssm` (see the README), and internet access on the first run
# (the weights are downloaded from https://huggingface.co/LUHAI/FirePFN and cached).
#
# Run as a script (`python examples/firepfn_classifier.py`) or open
# `examples/firepfn_classifier.ipynb`.

# %%
import time

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from firepfn import FirePFNClassifier

# %% [markdown]
# ## 1. Binary classification
#
# The weights are downloaded on the first `fit` (and loaded once per process). For comparison,
# we also fit scikit-learn's gradient-boosted trees.

# %%
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

clf = FirePFNClassifier()
t0 = time.perf_counter()
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)  # shape (n_test, n_classes), columns ordered like clf.classes_
print(f"FirePFN   fit+predict {time.perf_counter() - t0:5.1f}s (first call: loads the weights, compiles kernels)")
print(f"  accuracy {accuracy_score(y_test, proba.argmax(1)):.4f}"
      f"  ROC AUC {roc_auc_score(y_test, proba[:, 1]):.4f}  log loss {log_loss(y_test, proba):.4f}")

gbt = HistGradientBoostingClassifier(random_state=0).fit(X_train, y_train)
p_gbt = gbt.predict_proba(X_test)
print(f"HistGBT   accuracy {accuracy_score(y_test, p_gbt.argmax(1)):.4f}"
      f"  ROC AUC {roc_auc_score(y_test, p_gbt[:, 1]):.4f}  log loss {log_loss(y_test, p_gbt):.4f}")

# %% [markdown]
# ## 2. Multiclass with string labels
#
# Labels can be any type that scikit-learn accepts; `predict` returns the original labels.

# %%
wine = load_wine()
X, y = wine.data, wine.target_names[wine.target]  # e.g. "class_0"
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

clf = FirePFNClassifier().fit(X_train, y_train)
print("classes:", clf.classes_)
print("predictions:", clf.predict(X_test[:5]), " true:", y_test[:5])
print(f"accuracy {clf.score(X_test, y_test):.4f}")

# %% [markdown]
# ## 3. Missing values
#
# Numeric inputs may contain NaN; no imputation needed.

# %%
X, y = load_breast_cancer(return_X_y=True)
rng = np.random.default_rng(0)
X = X.copy()
X[rng.random(X.shape) < 0.2] = np.nan  # 20% missing entries
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

clf = FirePFNClassifier().fit(X_train, y_train)
print(f"accuracy with 20% missing values: {clf.score(X_test, y_test):.4f}")

# %% [markdown]
# ## 4. pandas DataFrames with categorical / string columns
#
# `FirePFNClassifier` itself takes numeric arrays. `make_dataframe_classifier` wraps it and
# encodes non-numeric columns (ordinal encoding; out-of-fold target encoding for
# high-cardinality columns on binary tasks).

# %%
from firepfn.encoding import make_dataframe_classifier

rng = np.random.default_rng(0)
n = 2000
df = pd.DataFrame({
    "age": rng.integers(18, 80, size=n),
    "income": rng.lognormal(10, 0.5, size=n).round(2),
    "city": rng.choice(["Hannover", "Berlin", "Munich", "Hamburg"], size=n),
    "plan": pd.Categorical(rng.choice(["basic", "plus", "premium"], size=n)),
})
df.loc[rng.random(n) < 0.05, "city"] = None  # missing categories are fine too
logit = (0.03 * (df["age"] - 50) + (df["plan"] == "premium") * 1.5
         - (df["city"] == "Berlin") * 1.0 + rng.normal(0, 0.5, size=n))
y = np.where(logit > 0, "churn", "stay")

df_train, df_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=0,
                                                      stratify=y)
clf = make_dataframe_classifier(FirePFNClassifier())
clf.fit(df_train, y_train)
print(df_test.head())
print("P(churn), P(stay):\n", clf.predict_proba(df_test.head()).round(3))
print(f"accuracy {clf.score(df_test, y_test):.4f}")

# %% [markdown]
# ## 5. More than 10 classes
#
# The model has 10 outputs. With more classes, `many_class_strategy` decides how to decompose
# the task: `"tree"` (default, fast), `"ecoc"` (slightly more accurate, about 3x slower) or
# `"ovr"`.

# %%
X, y = make_classification(n_samples=3000, n_features=20, n_informative=15, n_classes=15,
                           n_clusters_per_class=1, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

for strategy in ["tree", "ecoc"]:
    clf = FirePFNClassifier(many_class_strategy=strategy).fit(X_train, y_train)
    print(f"{strategy:5s} accuracy {clf.score(X_test, y_test):.4f}")

# %% [markdown]
# ## 6. scikit-learn tooling
#
# Being a regular estimator, it works with `cross_val_score`, `GridSearchCV`, `Pipeline`, ...

# %%
X, y = load_breast_cancer(return_X_y=True)
scores = cross_val_score(FirePFNClassifier(), X, y, cv=5, scoring="roc_auc")
print(f"5-fold ROC AUC: {scores.mean():.4f} +- {scores.std():.4f}")

# %% [markdown]
# ## 7. Useful options
#
# | option | default | effect |
# |---|---|---|
# | `n_estimators` | `2` | ensemble members (different class / feature / row shifts); more is slower, often a bit better |
# | `max_context_rows` | `None` | every training row is context (streams beyond 262k rows); an int splits larger training sets into disjoint stratified parts, one per member |
# | `context_sampling` | `"disjoint"` | with an int `max_context_rows`: `"shared"` gives all members one stratified subset |
# | `encoder_temp_cap`, `head_temp_cap` | `65_536`, `200_000` | context length at which the encoder's / the head's log(n) attention temperature stops growing (long contexts); `None` = no cap |
# | `max_features` | `200` | wider tables are reduced by ANOVA feature selection |
# | `softmax_temperature` | `1.0` | divides the logits before the softmax |
# | `precision` | `"bf16"` | `"fp16"` / `"fp32"` autocast precision |
# | `model_path` | `None` | local checkpoint instead of the Hugging Face download (or set `FIREPFN_MODEL_PATH`) |
# | `random_state` | `42` | seeds subsampling and ensemble shifts |
#
# Offline use: `huggingface-cli download LUHAI/FirePFN fire-pfn.ckpt --local-dir .`, then
# `FirePFNClassifier(model_path="fire-pfn.ckpt")`.

# %%
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
for n_est in [1, 2, 4]:
    clf = FirePFNClassifier(n_estimators=n_est).fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    print(f"n_estimators={n_est}: log loss {log_loss(y_test, proba):.4f}")
