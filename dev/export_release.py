"""Export the FIRE-PFN release checkpoint from the research training checkpoint and verify it.

    python dev/export_release.py SRC.cpkt DST.ckpt [--release 135-e250|131-e140]

1. export (weights + complete model config + metadata; read back and compared tensor by tensor),
2. print a summary (parameters per module, dtypes, file sizes, sha256) and write DST.json,
3. predict_proba with FIREPFNClassifier from SRC and from DST on a few datasets: must be identical.

Maintainer script (needs a GPU and the research checkpoint); not part of the public release.
"""
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def datasets():
    from sklearn.datasets import (
        load_breast_cancer,
        load_digits,
        load_wine,
        make_classification,
    )
    rng = np.random.RandomState(0)
    out = {}
    for name, fn in [("breast_cancer", load_breast_cancer), ("wine", load_wine), ("digits", load_digits)]:
        X, y = fn(return_X_y=True)
        out[name] = (X, y)
    # > 10 classes: class tree; > 200 features: f_classif selection
    out["synth_15cls_250feat"] = make_classification(n_samples=1500, n_features=250, n_informative=30,
                                                     n_classes=15, n_clusters_per_class=1, random_state=0)
    out["synth_binary_nan"] = make_classification(n_samples=800, n_features=20, random_state=1)
    out["synth_binary_nan"][0][rng.rand(800, 20) < 0.05] = np.nan
    return out


def predict_all(model_path):
    from sklearn.model_selection import train_test_split

    from firepfn import FIREPFNClassifier
    res = {}
    for name, (X, y) in datasets().items():
        Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        clf = FIREPFNClassifier(model_path=model_path).fit(Xtr, ytr)
        res[name] = clf.predict_proba(Xte)
    return res


# Provenance of the released training checkpoints (research run names; every stage continues from the
# previous stage's final model, the same prior and recipe with ctx buckets up to 32768 rows).
RELEASES = {
    "131-e140": {
        "source_run": "hydrapfn7_131_124_ctx100 (stage 2), continued from hydrapfn7_124_kumo_large (stage 1)",
        "source_epoch": "140",
    },
    "135-e250": {
        "source_run": "hydrapfn7_135_133_ctx100_cyc3 (stage 2, lr cycle 3 of 3), continued from "
                      "hydrapfn7_133_131_ctx100_cyc2b (cycle 2) <- hydrapfn7_131_124_ctx100 (cycle 1) "
                      "<- hydrapfn7_124_kumo_large (stage 1)",
        "source_epoch": "250 (final epoch of cycle 3; cycles 1-3 have 250 epochs each)",
    },
}


def main(src, dst, release="135-e250"):
    from firepfn.loading import export_release_checkpoint
    meta = {
        "name": "FIRE-PFN",
        **RELEASES[release],
        "source_sha256": sha256(src),
        "training_data": "synthetic only: TabICLv2 graph_scm prior (tabicl 2.2.0)",
        "license": "BSD-3-Clause for all parameters except table_encoder.*; "
                   "table_encoder.* (Kumo-Tabular encoder) is OpenMDW-1.1",
        "kumo_encoder": "table_encoder.* = nvidia/Kumo-Tabular large/classifier.pt revision v1.0.1, "
                        "frozen; licensed under OpenMDW-1.1, Copyright (c) 2026 NVIDIA CORPORATION "
                        "& AFFILIATES",
    }
    info = export_release_checkpoint(src, dst, meta=meta)

    ck = torch.load(dst, map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    per_module = Counter()
    dtypes = Counter()
    for k, v in sd.items():
        per_module[k.split(".")[0]] += v.numel()
        dtypes[str(v.dtype)] += v.numel()
    summary = {"file": os.path.basename(dst), "size_bytes": os.path.getsize(dst),
               "source_size_bytes": os.path.getsize(src), "meta": info, "config": ck["config"],
               "n_tensors": len(sd), "parameters_per_module": dict(per_module),
               "parameters_per_dtype": dict(dtypes)}
    print(json.dumps(summary, indent=2))
    with open(dst + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print("### export OK", flush=True)

    p_src, p_dst = predict_all(src), predict_all(dst)
    ok = True
    for name in p_src:
        a, b = p_src[name], p_dst[name]
        same = a.shape == b.shape and np.array_equal(a, b)
        ok &= same
        print(f"{name:22s} shape={a.shape} identical={same} max|diff|="
              f"{np.abs(a - b).max() if a.shape == b.shape else 'shape mismatch'}")
    print("### RELEASE CHECKPOINT PASS" if ok else "### RELEASE CHECKPOINT FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--release", choices=sorted(RELEASES), default="135-e250")
    a = ap.parse_args()
    main(a.src, a.dst, a.release)
