# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Many-class classification by decomposition into problems the base model handles natively.

FIRE-PFN's decoder has a fixed number of logits (10). ``ClassDecomposition`` turns a K-class
problem into a set of base problems with at most ``max_classes`` classes each and recombines
their probabilities. Strategies:

ovr
    One binary problem per class (class k vs. rest); P(k|x) proportional to p_k(1|x).

ecoc
    Error-correcting output codes. Each code column partitions the classes into
    ``code_arity`` groups (2 = classic binary ECOC; up to ``max_classes`` uses the model's
    native multiclass head, so far fewer columns are needed). Columns are random balanced
    partitions; extra columns are drawn until every pair of classes differs in at least
    ``min_distance`` columns. Decoding (``decoding``) is log-linear:
    "product":   log P(c|x) = sum_j  log p_j(group_j(c) | x) + const  (columns treated as
                 independent evidence -- the standard probabilistic ECOC decoding);
    "geometric": log P(c|x) = mean_j log p_j(group_j(c) | x) + const  (= product tempered by
                 the number of columns; much flatter, badly under-confident for long binary
                 codes).

nd
    Nested dichotomies / polychotomies: a class tree whose internal nodes split their classes
    into groups, each node fitted on the rows of its classes; P(c|x) = product of branch
    probabilities along the root-to-leaf path. A node with at most ``leaf_classes`` classes is
    one native multiclass fit (``leaf_classes=2`` + ``arity=2`` = classic nested dichotomy;
    the default ``leaf_classes=max_classes`` gives the shallowest tree). ``n_trees > 1``
    averages independently drawn trees (ensemble of nested dichotomies). Split rules:

      random       classes shuffled and dealt into groups of equal class count.
      random_pair  generalisation of Leathart et al.'s random-pair split to g groups: draw g
                   anchor classes, fit the base model natively on the anchors only, and send
                   every other class to the anchor its training rows are (on average) most
                   probably predicted as: data-driven in the model's own decision space, and
                   random through the anchor draw (default).
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

STRATEGIES = ("ovr", "ecoc", "nd")
ND_SPLITS = ("random", "random_pair")
_EPS = 1e-7


class _Node:
    __slots__ = ("classes", "groups", "estimator", "children", "est_classes")

    def __init__(self, classes):
        self.classes = classes
        self.groups = None
        self.estimator = None
        self.children = []
        self.est_classes = None


def _proba_columns(est, X, n):
    """predict_proba with columns aligned to labels 0..n-1 (absent labels -> 0)."""
    p = est.predict_proba(X)
    out = np.zeros((p.shape[0], n))
    for j, c in enumerate(np.asarray(est.classes_).astype(int)):
        out[:, c] = p[:, j]
    return out


class ClassDecomposition(BaseEstimator, ClassifierMixin):
    """K-class classifier from base problems with <= ``max_classes`` classes each.

    Parameters
    ----------
    base_estimator : classifier with predict_proba, cloned per base problem. Labels it sees
        are always 0..g-1.
    strategy : {"ovr", "ecoc", "nd"}
    max_classes : int -- the base model's native class budget.
    split : {"random_pair", "random"} -- nd only, default "random_pair".
    n_trees : int -- nd only, ensemble size.
    leaf_classes : int or None -- nd only, default max_classes.
    arity : int or "auto" -- nd only, groups per internal node; "auto" = fewest groups that
        keep every node within leaf_classes: min(max_classes, ceil(k / leaf_classes)).
    code_arity : int or None -- ecoc only, groups per column (2..max_classes), default
        max_classes.
    n_columns : int or None -- ecoc only, default ceil(3 * ln K / ln code_arity).
    min_distance : int -- ecoc only, minimum pairwise code distance (columns are added
        until it holds).
    decoding : {"product", "geometric"} -- ecoc only, see module docstring.
    max_rows_per_class : int -- rows per class used for the random-pair assignment.
    random_state : int
    """

    def __init__(self, base_estimator, strategy="nd", max_classes=10, split="random_pair",
                 n_trees=1, leaf_classes=None, arity="auto", code_arity=None, n_columns=None,
                 min_distance=2, decoding="product", max_rows_per_class=300,
                 random_state=0):
        self.base_estimator = base_estimator
        self.strategy = strategy
        self.max_classes = max_classes
        self.split = split
        self.n_trees = n_trees
        self.leaf_classes = leaf_classes
        self.arity = arity
        self.code_arity = code_arity
        self.n_columns = n_columns
        self.min_distance = min_distance
        self.decoding = decoding
        self.max_rows_per_class = max_rows_per_class
        self.random_state = random_state

    # ------------------------------------------------------------------ helpers

    def _fit_base(self, X, labels):
        est = clone(self.base_estimator)
        est.fit(X, labels)
        self.n_base_fits_ += 1
        return est

    def _class_sample(self, y, c, rng):
        idx = np.flatnonzero(y == c)
        if len(idx) > self.max_rows_per_class:
            idx = rng.choice(idx, self.max_rows_per_class, replace=False)
        return idx

    # ------------------------------------------------------------------ OvR

    def _fit_ovr(self, X, y):
        self.ovr_ = [self._fit_base(X, (y == k).astype(np.int64)) for k in range(self.n_classes_)]

    def _proba_ovr(self, X):
        p = np.stack([_proba_columns(e, X, 2)[:, 1] for e in self.ovr_], axis=1)
        return p

    # ------------------------------------------------------------------ ECOC

    def _make_code(self, K, a, rng):
        n_cols = self.n_columns or max(2, math.ceil(3 * math.log(K) / math.log(a)))
        cols = []

        def column():
            perm = rng.permutation(K)
            col = np.empty(K, dtype=np.int64)
            for g, part in enumerate(np.array_split(perm, a)):
                col[part] = g
            return col

        cols = [column() for _ in range(n_cols)]
        for _ in range(8 * n_cols):                       # add columns until separated
            code = np.stack(cols, axis=1)                 # (K, n_cols)
            dist = (code[:, None, :] != code[None, :, :]).sum(-1)
            np.fill_diagonal(dist, 10**9)
            if dist.min() >= min(self.min_distance, len(cols)) and dist.min() >= 1:
                break
            cols.append(column())
        return np.stack(cols, axis=1)

    def _fit_ecoc(self, X, y, rng):
        K = self.n_classes_
        a = max(2, min(self.code_arity or self.max_classes, self.max_classes, K))
        self.code_ = self._make_code(K, a, rng)           # (K, n_cols)
        self.code_arity_ = a
        self.ecoc_ = [self._fit_base(X, self.code_[y, j]) for j in range(self.code_.shape[1])]

    def _proba_ecoc(self, X):
        logp = np.zeros((X.shape[0], self.n_classes_))
        for j, est in enumerate(self.ecoc_):
            pj = np.clip(_proba_columns(est, X, self.code_arity_), _EPS, 1.0)
            logp += np.log(pj[:, self.code_[:, j]])
        if self.decoding == "geometric":
            logp /= len(self.ecoc_)
        elif self.decoding != "product":
            raise ValueError(f"unknown decoding {self.decoding!r}")
        logp -= logp.max(axis=1, keepdims=True)
        return np.exp(logp)

    # ------------------------------------------------------------------ nested dichotomies

    def _n_groups(self, k):
        leaf = self.leaf_classes or self.max_classes
        if self.arity == "auto":
            g = math.ceil(k / leaf)
        else:
            g = int(self.arity)
        return max(2, min(g, self.max_classes, k))

    @staticmethod
    def _deal(classes, g, rng):
        return [p for p in np.array_split(rng.permutation(classes), g) if len(p)]

    def _split_classes(self, classes, X, y, rng):
        g = self._n_groups(len(classes))
        if self.split == "random":
            return self._deal(classes, g, rng)
        if self.split == "random_pair":
            anchors = rng.choice(classes, g, replace=False)
            a_idx = np.concatenate([self._class_sample(y, c, rng) for c in anchors])
            a_lab = np.searchsorted(np.sort(anchors), y[a_idx])
            order = np.argsort(anchors)                   # sorted position -> group id
            est = self._fit_base(X[a_idx], a_lab)
            groups = [[c] for c in anchors]
            rest = [c for c in classes if c not in set(anchors.tolist())]
            for c in rest:
                p = _proba_columns(est, X[self._class_sample(y, c, rng)], g).mean(0)
                groups[int(order[int(np.argmax(p))])].append(c)
            return [np.asarray(gr) for gr in groups]
        raise ValueError(f"unknown split: {self.split!r} (choose from {ND_SPLITS})")

    def _fit_node(self, classes, X, y, rng):
        node = _Node(np.asarray(classes))
        if len(classes) == 1:
            return node
        mask = np.isin(y, classes)
        Xn, yn = X[mask], y[mask]
        leaf = self.leaf_classes or self.max_classes
        if len(classes) <= leaf:
            lookup = {c: i for i, c in enumerate(classes)}
            meta = np.fromiter((lookup[c] for c in yn), dtype=np.int64, count=len(yn))
        else:
            node.groups = self._split_classes(np.asarray(classes), X, y, rng)
            lookup = {c: gi for gi, grp in enumerate(node.groups) for c in grp}
            meta = np.fromiter((lookup[c] for c in yn), dtype=np.int64, count=len(yn))
        node.estimator = self._fit_base(Xn, meta)
        if node.groups is not None:
            node.children = [self._fit_node(gr, X, y, rng) for gr in node.groups]
        return node

    def _node_proba(self, node, X, out, weight):
        if len(node.classes) == 1:
            out[:, node.classes[0]] += weight
            return
        n_out = len(node.classes) if node.groups is None else len(node.groups)
        p = _proba_columns(node.estimator, X, n_out)
        if node.groups is None:
            for i, c in enumerate(node.classes):
                out[:, c] += weight * p[:, i]
            return
        for gi, child in enumerate(node.children):
            self._node_proba(child, X, out, weight * p[:, gi])

    def _fit_nd(self, X, y):
        self.trees_ = []
        for t in range(self.n_trees):
            rng = np.random.default_rng(self.random_state + 1000 * t)
            self.trees_.append(self._fit_node(np.arange(self.n_classes_), X, y, rng))

    def _proba_nd(self, X):
        out = np.zeros((X.shape[0], self.n_classes_))
        for tree in self.trees_:
            self._node_proba(tree, X, out, np.ones(X.shape[0]))
        return out

    # ------------------------------------------------------------------ public API

    def fit(self, X, y):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r} (choose from {STRATEGIES})")
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_base_fits_ = 0
        rng = np.random.default_rng(self.random_state)
        {"ovr": lambda: self._fit_ovr(X, y),
         "ecoc": lambda: self._fit_ecoc(X, y, rng),
         "nd": lambda: self._fit_nd(X, y)}[self.strategy]()
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "n_base_fits_")
        X = np.asarray(X, dtype=np.float32)
        p = {"ovr": self._proba_ovr, "ecoc": self._proba_ecoc, "nd": self._proba_nd}[self.strategy](X)
        p = np.clip(p, 0, None)
        return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
