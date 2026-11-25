"""The blocked preprocessing (firepfn/preprocessing.py) == the plain single-threaded numpy original, bit for bit.

    python dev/check_preprocessing.py [--time]

Reference = the original, unblocked implementations of DataNormalizer / ConstantFeatureRemover /
OutlierClipper, copied below. Fits the steps (alone and as the pipeline) on tables with NaN, inf,
constant, all-NaN and heavy-tailed columns, at sizes below and above the blocking threshold, C- and Fortran-ordered, and
compares the fitted statistics and the transformed train and test rows with assert_array_equal.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firepfn import preprocessing as P  # noqa: E402


class RefNormalizer:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.nanstd(X, axis=0) + 1e-6
        return self

    def transform(self, X):
        return np.clip((np.asarray(X, dtype=np.float32) - self.mean_) / self.std_, -100.0, 100.0)


class RefConstant:
    def fit(self, X):
        X = np.asarray(X)
        self.mask_ = np.array([len(np.unique(X[:, col])) > 1 for col in range(X.shape[1])])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask_]


class RefClipper:
    n_sigma = 4

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32)
        mean1 = np.nanmean(X, axis=0)
        std1 = np.nanstd(X, axis=0)
        cut1 = std1 * self.n_sigma
        inlier = (X >= mean1 - cut1) & (X <= mean1 + cut1) & ~np.isnan(X)
        count = inlier.sum(axis=0)
        masked_sum = np.where(inlier, X, 0.0).sum(axis=0)
        mean2 = np.where(count > 0, masked_sum / np.maximum(count, 1), mean1)
        masked_sq = np.where(inlier, (X - mean2) ** 2, 0.0).sum(axis=0)
        std2 = np.sqrt(np.where(count > 0, masked_sq / np.maximum(count, 1), std1 ** 2))
        cut2 = std2 * self.n_sigma
        self.lower_, self.upper_ = mean2 - cut2, mean2 + cut2
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32).copy()
        X = np.maximum(-np.log1p(np.abs(X)) + self.lower_, X)
        return np.minimum(np.log1p(np.abs(X)) + self.upper_, X)


def make_table(rng, n, f, nan=0.03, special=True):
    X = (rng.standard_t(3, size=(n, f)) * rng.uniform(0.5, 5, size=f)).astype(np.float32)
    if nan:
        X[rng.random((n, f)) < nan] = np.nan
    if special and f >= 8:
        X[:, 1] = 3.0                                  # constant
        X[:, 2] = np.nan                               # all NaN
        X[:, 3] = np.where(rng.random(n) < 0.5, np.nan, 7.0)   # one value + NaN
        X[::97, 4] = np.inf                            # inf
        X[::89, 5] = -np.inf
        X[:, 6] = (rng.random(n) < 0.5).astype(np.float32)     # binary
        X[:, 7] = 0.0
        X[0, 7] = -0.0
    return X


def same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
        raise SystemExit(f"MISMATCH {what}: shapes {a.shape} {b.shape}, max|diff| "
                         f"{np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))) if a.shape == b.shape else 'n/a'}")


def check(n, f, nan, seed, order="C"):
    rng = np.random.default_rng(seed)
    X, Xt = make_table(rng, n, f, nan), make_table(rng, max(50, n // 3), f, nan)
    if order == "F":                      # e.g. what X[:, columns] returns
        X, Xt = np.asfortranarray(X), np.asfortranarray(Xt)
    new, ref = P.DataNormalizer().fit(X), RefNormalizer().fit(X)
    same(new.mean_, ref.mean_, "normalizer mean"); same(new.std_, ref.std_, "normalizer std")
    Z, Zref = new.transform(X), ref.transform(X)
    same(Z, Zref, "normalizer transform")
    newc, refc = P.ConstantFeatureRemover().fit(Z), RefConstant().fit(Zref)
    same(newc.mask_, refc.mask_, "constant mask")
    Z, Zref = newc.transform(Z), refc.transform(Zref)
    newo, refo = P.OutlierClipper().fit(Z), RefClipper().fit(Zref)
    same(newo.lower_, refo.lower_, "clipper lower"); same(newo.upper_, refo.upper_, "clipper upper")
    # The original clipper returns float64 (its bounds are float64); the next step, FeatureCountScaler,
    # rounds to float32 first, so the threaded version emits that float32 directly.
    same(newo.transform(Z), refo.transform(Zref).astype(np.float32), "clipper transform (train)")
    zt = newc.transform(new.transform(Xt)); zt_ref = refc.transform(ref.transform(Xt))
    same(newo.transform(zt), refo.transform(zt_ref).astype(np.float32), "clipper transform (test)")
    # the whole pipeline (no feature selection) against the reference chain + the unchanged scaler
    pipe = P.make_preprocessing_pipeline(max_features=200, feature_selection="none")
    y = rng.integers(0, 2, size=n)
    out = pipe.fit_transform(X, y)
    ref_out = P.FeatureCountScaler(200).fit(Zref).transform(RefClipper().fit(Zref).transform(Zref))
    same(out, ref_out, "pipeline fit_transform")
    ref_test = P.FeatureCountScaler(200).fit(Zref).transform(refo.transform(zt_ref))
    same(pipe.transform(Xt), ref_test, "pipeline transform (test rows)")


if __name__ == "__main__":
    n_cases = 0
    for n, f in [(300, 20), (5000, 60), (40000, 33), (40000, 65), (30000, 97), (60000, 170), (33333, 213), (200000, 12), (4000, 40),
                 (12000, 500), (50000, 31), (200000, 10)]:
        for nan in (0.0, 0.03):
            for seed in (0, 1):
                for order in ("C", "F"):
                    check(n, f, nan, seed, order); n_cases += 1
    print(f"### PREPROCESSING IDENTICAL on {n_cases} tables (statistics and train / test transforms, bit for bit)")
    if "--time" in sys.argv:
        import os
        rng = np.random.default_rng(0)
        for n, f in [(33333, 212), (50666, 170), (47678, 47)]:
            X = make_table(rng, n, f, 0.0, special=False)
            y = rng.integers(0, 2, size=n)
            ts = []
            for _ in range(7):
                pipe = P.make_preprocessing_pipeline(200, "none")
                t = time.perf_counter(); pipe.fit_transform(X, y); ts.append(time.perf_counter() - t)
            print(f"  fit_transform {n} x {f}: min {min(ts) * 1000:.0f} ms, median {np.median(ts) * 1000:.0f} ms", flush=True)
