# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Fit + predict time and peak GPU memory of FirePFN against the number of context rows.

For every context size, in a fresh process (clean CUDA context and peak-memory counter; an
out-of-memory error cannot affect later sizes):

1. warmup: an untimed fit + predict_proba on independently drawn data of exactly the same shape
   (CUDA init, checkpoint loading, shape-specialised kernel autotuning, allocator growth);
   ``--warmup-rows`` uses that many context rows instead, and 0 skips it (``warmup_time`` empty).
   from about 16M rows on, the warmup takes only 1-4% longer than the timed run;
2. timed: ``fit(X_train, y_train)`` then ``predict_proba(X_test)``, with a CUDA synchronize before
   every clock read; repeated while the timed total stays below ``--repeat-budget`` seconds (at
   most ``--max-repeats`` times) and the medians are reported.

The number of test rows is fixed (default 1000), so the curve shows the cost of the labelled
context. Data: sklearn's make_classification. Once a size fails (OOM, error, timeout) or takes
longer than ``--max-seconds``, larger sizes are skipped.

``status`` per row: ``ok``; ``oom`` / ``error`` (message in ``error``); ``timeout`` (the per-size
process was killed, no message); ``exit<code>``; ``over_budget`` -- a valid measurement (times,
memory and AUC filled in) that took longer than ``--max-seconds``, so it is the last size tried.
Treat ``ok`` and ``over_budget`` rows as measurements. Which context-encoding path the timed
runs took (firepfn.model.stream_infer): ``streaming`` (context longer than
FIREPFN_STREAM_CTX_ROWS), ``token_recompute`` (the encoder's full token buffer did not fit on the
GPU, so every column summary was recomputed in its own pass over the context -- markedly slower
per row), ``host_offload`` / ``host_buffer_gib`` (context buffer kept in host memory; not in
``peak_gpu_mem_gb``). The paper's grid:

    for F in 20 200 500; do
      python -m firepfn.eval.runtime --n-features $F --output results/runtime/f${F}_mine.csv
    done
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SIZES = [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000,
                 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000]


def make_data(n_train, n_test, n_features, n_classes, seed):
    from sklearn.datasets import make_classification
    n_inf = max(2, min(n_features, n_features // 2))
    X, y = make_classification(
        n_samples=n_train + n_test, n_features=n_features, n_informative=n_inf,
        n_redundant=min(n_features - n_inf, n_features // 4), n_classes=n_classes,
        n_clusters_per_class=2, flip_y=0.05, class_sep=1.0, random_state=seed)
    X = pd.DataFrame(X.astype(np.float32), columns=[f"f{i}" for i in range(n_features)])
    y = pd.Series(y, name="target")
    return (X.iloc[:n_train].reset_index(drop=True), y.iloc[:n_train].reset_index(drop=True),
            X.iloc[n_train:].reset_index(drop=True), y.iloc[n_train:].reset_index(drop=True))


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _worker(q, model_name, model_kwargs, n_train, a):
    import torch
    from sklearn.metrics import roc_auc_score

    from firepfn.eval.tabarena import make_model
    from firepfn.model import stream_infer

    row = {"model": model_name, "n_train": n_train, "status": "ok"}
    try:
        n_warm = n_train if a["warmup_rows"] is None else a["warmup_rows"]
        if n_warm > 0:
            Xw, yw, Xwt, _ = make_data(n_warm, a["n_test"], a["n_features"], a["n_classes"],
                                       seed=10_000 + n_train)
            t = time.perf_counter()
            m = make_model(model_kwargs).fit(Xw, yw)
            m.predict_proba(Xwt)
            _sync()
            row["warmup_time"] = time.perf_counter() - t
            del m, Xw, yw, Xwt

        X, y, Xt, yt = make_data(n_train, a["n_test"], a["n_features"], a["n_classes"],
                                 seed=n_train)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        stream_infer.reset_path_stats()   # inference path of the timed runs only
        fits, preds = [], []
        while len(fits) < a["max_repeats"]:
            m = make_model(model_kwargs)
            _sync()
            t0 = time.perf_counter()
            m.fit(X, y)
            _sync()
            t1 = time.perf_counter()
            proba = m.predict_proba(Xt)
            _sync()
            t2 = time.perf_counter()
            fits.append(t1 - t0)
            preds.append(t2 - t1)
            if sum(fits) + sum(preds) > a["repeat_budget"]:
                break
        classes = list(m.classes_)
        row["roc_auc"] = (roc_auc_score(yt, proba[:, classes.index(1)]) if a["n_classes"] == 2
                          else roc_auc_score(yt, proba, multi_class="ovo", labels=classes))
        row.update(
            n_repeats=len(fits), fit_time=statistics.median(fits),
            pred_time=statistics.median(preds),
            total_time=statistics.median([f + p for f, p in zip(fits, preds)]),
            total_time_min=min(f + p for f, p in zip(fits, preds)),
            peak_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 2**30
                             if torch.cuda.is_available() else np.nan),
            hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
        st = stream_infer.path_stats()  # which context-encoding path FirePFN took
        row.update(streaming=st["any_stream"], token_recompute=st["token_recompute"],
                   host_offload=st["host_offload"], host_buffer_gib=st["host_buffer_gib"])
    except Exception as e:  # noqa: BLE001 -- recorded; decides the cutoff
        msg = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        row["status"] = "oom" if "out of memory" in msg.lower() else "error"
        row["error"] = msg
        print(f"[n={n_train}] {row['status']}: {msg}", flush=True)
    q.put(row)


def run_one(ctx, model_name, model_kwargs, n_train, a, timeout):
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, model_name, model_kwargs, n_train, a))
    p.start()
    try:
        row = q.get(timeout=timeout)
    except Exception:  # noqa: BLE001
        row = {"model": model_name, "n_train": n_train, "status": "timeout"}
    p.join(timeout=60)
    if p.is_alive():
        p.terminate()
        p.join()
    if p.exitcode not in (0, None) and row.get("status") == "ok":
        row["status"] = f"exit{p.exitcode}"
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", required=True, type=Path, help="result CSV (resumed if present)")
    ap.add_argument("--name", default="FirePFN", help="model name in the CSV")
    ap.add_argument("--model-path", default=None, help="checkpoint (default: released weights)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="further FirePFNClassifier arguments")
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-features", type=int, default=20)
    ap.add_argument("--n-classes", type=int, default=2)
    ap.add_argument("--max-repeats", type=int, default=3)
    ap.add_argument("--repeat-budget", type=float, default=120.0,
                    help="stop repeating once the timed seconds add up to more than this")
    ap.add_argument("--max-seconds", type=float, default=1800.0,
                    help="skip larger sizes after a fit + predict above this")
    ap.add_argument("--warmup-rows", type=int, default=None,
                    help="context rows of the untimed warmup (default: same as the timed run; 0: none)")
    ap.add_argument("--timeout", type=float, default=3 * 3600,
                    help="per-size process timeout, warmup included")
    args = ap.parse_args(argv)

    # The full training set as context (the estimators' default since 2026-12; set explicitly so
    # the grid always measures how FirePFN scales with the context size). --set
    # max_context_rows=100000 gives a 100k-row context cap instead.
    kwargs = {"model_path": args.model_path, "max_context_rows": None}
    for kv in args.set:
        k, _, v = kv.partition("=")
        kwargs[k] = json.loads(v)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out) if out.exists() else pd.DataFrame()
    done = set(df["n_train"]) if not df.empty else set()
    total = df["total_time"].fillna(0) if "total_time" in df else 0  # absent if every row failed
    stopped = not df.empty and bool(((df["status"] != "ok") | (total > args.max_seconds)).any())

    a = dict(n_test=args.n_test, n_features=args.n_features, n_classes=args.n_classes,
             max_repeats=args.max_repeats, repeat_budget=args.repeat_budget,
             warmup_rows=args.warmup_rows)
    meta = dict(n_test=args.n_test, n_features=args.n_features, n_classes=args.n_classes,
                n_cpus=len(os.sched_getaffinity(0)))
    ctx = mp.get_context("spawn")
    for n in sorted(args.sizes):
        if n in done or stopped:
            continue
        print(f"=== n_train={n} ===", flush=True)
        row = {**run_one(ctx, args.name, kwargs, n, a, args.timeout), **meta}
        if row["status"] == "ok" and row.get("total_time", 0) > args.max_seconds:
            row["status"] = "over_budget"
        print({k: row.get(k) for k in ("status", "fit_time", "pred_time", "total_time",
                                       "peak_gpu_mem_gb", "roc_auc")}, flush=True)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(out)
        if row["status"] != "ok":
            print("--> no larger sizes", flush=True)
            stopped = True
    print(f"Results in {out}", flush=True)


if __name__ == "__main__":
    main()
