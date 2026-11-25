"""Equivalence of the release package (firepfn) with the research code (hydrapfn) at inference.

Run each side in its own process (both patch LayerNorm kernels at import), then compare:

    python dev/check_equivalence.py old OUT_old.npz   # PYTHONPATH=<research repo>
    python dev/check_equivalence.py new OUT_new.npz   # PYTHONPATH=<release repo>
    python dev/check_equivalence.py compare OUT_old.npz OUT_new.npz

Not part of the release; needs the research repo and its 131 e140 checkpoint.
"""
import os
import sys
import time

import numpy as np

CKPT = os.environ.get("FIREPFN_EQ_CKPT",
                      "/bigwork/nhwpmawe/hydrapfn/hydrapfn/trained_models/hydrapfn7_131_124_ctx100_epoch140.cpkt")
# (name, n_samples, n_features, n_classes, classifier kwargs common to both sides)
CASES = [
    ("bin_d20", 1500, 20, 2, {}),
    ("mc5_d40", 2000, 40, 5, {}),
    ("mc3_d260_fsel", 1500, 260, 3, {}),
    ("mc14_d30_ecoc", 3000, 30, 14, {"many_class_strategy": "ecoc_rest"}),   # > 10 classes
    # balanced class tree: research "tree" with enc_view "standard" (every node an ordinary fit)
    ("mc14_d30_tree", 3000, 30, 14, {"many_class_strategy": "tree_node"}),
    ("mc105_d30_tree", 6000, 30, 105, {"many_class_strategy": "tree_node"}),    # 11 + 10-class groups
    ("mc5_d40_ens4", 2000, 40, 5, {"n_estimators": 4}),
    ("mc4_d260_ens3", 1500, 260, 4, {"n_estimators": 3}),
]
STREAM_CASES = [("stream_mc3_d50", 6000, 50, 3, {})]   # run with small stream/segment thresholds


def make_data(n, d, k, seed=0):
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=n, n_features=d, n_informative=min(d, 12), n_redundant=0,
                               n_classes=k, n_clusters_per_class=1, random_state=seed)
    X[np.random.default_rng(seed).random(X.shape) < 0.02] = np.nan
    ntr = int(0.7 * n)
    return X[:ntr], y[:ntr], X[ntr:]


def pin_autotune():
    """EQ_PIN_AUTOTUNE=1: every Triton autotuner of mamba_ssm / fla keeps only its first config, so
    both processes run identical kernels (autotuning picks by timing; configs round bf16 differently)."""
    import importlib
    import pkgutil
    from triton.runtime.autotuner import Autotuner
    n = 0
    for pkg_name in ("mamba_ssm.ops.triton", "fla.ops"):
        pkg = importlib.import_module(pkg_name)
        for info in pkgutil.walk_packages(pkg.__path__, pkg_name + "."):
            try:
                mod = importlib.import_module(info.name)
            except Exception:
                continue
            for obj in list(vars(mod).values()):
                while obj is not None and not isinstance(obj, Autotuner) and hasattr(obj, "fn"):
                    obj = obj.fn
                if isinstance(obj, Autotuner) and len(obj.configs) > 1:
                    obj.configs = obj.configs[:1]
                    n += 1
    print(f"pinned {n} autotuners", flush=True)


def run(side, out):
    stream = os.environ.get("EQ_STREAM") == "1"
    cases = STREAM_CASES if stream else CASES
    if side == "old":
        from hydrapfn.inference.sklearn_interface import HydraPFNClassifier2

        def make(kw):
            kw = dict(kw)
            if kw.get("many_class_strategy") == "tree_node":
                kw.update(many_class_strategy="tree", many_class_kwargs={"enc_view": "standard"})
            # HydraPFN_131_e140_f_classif (hydrapfn/eval/bench/model_config.py)
            return HydraPFNClassifier2(checkpoint_path=CKPT, n_estimators=kw.pop("n_estimators", 1),
                                       max_features=200, num_pcps=1, feature_selection="f_classif", **kw)
    else:
        from firepfn import FirePFNClassifier

        def make(kw):
            # Research classifier defaults (the release defaults are T=1.0, a 100k-row cap and
            # two ensemble members).
            kw = dict(kw)
            kw["many_class_strategy"] = {"ecoc_rest": "ecoc", "tree_node": "tree"}.get(
                kw.get("many_class_strategy"), kw.get("many_class_strategy", "tree"))
            return FirePFNClassifier(model_path=CKPT, **{"softmax_temperature": 0.8,
                                                         "max_context_rows": None,
                                                         "n_estimators": 1, **kw})
    if os.environ.get("EQ_PIN_AUTOTUNE") == "1":
        pin_autotune()
    res = {}
    for name, n, d, k, kw in cases:
        Xtr, ytr, Xte = make_data(n, d, k)
        t0 = time.time()
        p = make(kw).fit(Xtr, ytr).predict_proba(Xte)
        res[name] = p
        print(f"[{side}] {name}: proba {p.shape}, {time.time() - t0:.1f}s", flush=True)
    np.savez(out, **res)


def compare(a, b):
    A, B = np.load(a), np.load(b)
    worst = 0.0
    for name in A.files:
        pa, pb = A[name], B[name]
        diff = float(np.abs(pa - pb).max())
        agree = float((pa.argmax(1) == pb.argmax(1)).mean())
        worst = max(worst, diff)
        print(f"{name:20s} max|dp| = {diff:.3e}   argmax agreement = {agree:.4f}")
    print(f"WORST max|dp| = {worst:.3e}")
    return worst


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        w = compare(sys.argv[2], sys.argv[3])
        sys.exit(0 if w < 1e-4 else 1)
    run(sys.argv[1], sys.argv[2])
