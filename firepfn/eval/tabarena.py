# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Evaluate FirePFN on the TabArena classification tasks (OpenML suite 457).

Protocol (as in the paper):

* every binary / multiclass task of the suite, with TabArena's official splits; all repeats x
  folds, at most 3 repeats for tasks with >= 2500 samples (``--lite``: repeat 0, fold 0 only);
* each split runs in a fresh process: an untimed warmup fit + predict on random data with the
  split's exact shape, dtypes, distinct values per column and class frequencies (pays for CUDA
  init, checkpoint loading and shape-specialised kernel autotuning), then the timed ``fit`` and
  ``predict``;
* metrics: accuracy and ROC AUC (binary), plus log loss (multiclass; TabArena's official
  multiclass metric). Multiclass ROC AUC is one-vs-one, macro averaged.

Results are appended to a CSV (one row per split) and the run resumes from it: splits that
already have all metrics are skipped, failed / timed-out splits are retried.

Data: compute nodes often have no internet access. Download the suite first (same
``OPENML_CACHE_DIR`` as the evaluation):

    python -m firepfn.eval.tabarena prefetch
    python -m firepfn.eval.tabarena run --output results/tabarena/fire-pfn_mine.csv
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

TABARENA_SUITE = 457
RESULT_KEYS = ["model", "task_id", "repeat", "fold"]
METRICS = {"binary": ["accuracy", "roc_auc"], "multiclass": ["accuracy", "roc_auc", "log_loss"]}


# ---------------------------------------------------------------------------------------------- #
#  Tasks
# ---------------------------------------------------------------------------------------------- #

def _suite_cache_file() -> Path:
    import openml
    return Path(openml.config.get_cache_directory()) / f"suite_{TABARENA_SUITE}_tasks.json"


def get_task_ids() -> list[int]:
    """Task ids of the suite (cached locally: openml always asks the server for suites)."""
    import openml
    cache = _suite_cache_file()
    if cache.exists():
        return json.loads(cache.read_text())
    task_ids = list(openml.study.get_suite(TABARENA_SUITE).tasks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(task_ids))
    return task_ids


def prefetch() -> None:
    """Download suite metadata, tasks, datasets and splits into the OpenML cache."""
    import openml
    if _suite_cache_file().exists():
        _suite_cache_file().unlink()
    task_ids = get_task_ids()
    print(f"Prefetching {len(task_ids)} tasks into {openml.config.get_cache_directory()}.",
          flush=True)
    failed = []
    for i, tid in enumerate(task_ids):
        try:   # same arguments as tabarena's get_task, plus the splits
            task = openml.tasks.get_task(tid, download_splits=True, download_data=True,
                                         download_qualities=True,
                                         download_features_meta_data=True)
            task.get_dataset().get_data(task.target_name)
            print(f"  [{i + 1}/{len(task_ids)}] task {tid}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(tid)
            print(f"  [{i + 1}/{len(task_ids)}] task {tid} FAILED: {e}", flush=True)
    if failed:
        raise SystemExit(f"Failed to prefetch tasks: {failed}")


# ---------------------------------------------------------------------------------------------- #
#  One split
# ---------------------------------------------------------------------------------------------- #

def make_model(model_kwargs: dict):
    """FirePFNClassifier(**model_kwargs) behind the DataFrame encoding of firepfn.encoding.
    The keys "target_encode_min_levels" (default 500; None = off) and "id_guard" (default True)
    are passed to the encoding."""
    from firepfn import FirePFNClassifier
    from firepfn.encoding import make_dataframe_classifier
    kw = dict(model_kwargs)
    te = kw.pop("target_encode_min_levels", 500)
    id_guard = kw.pop("id_guard", True)
    return make_dataframe_classifier(FirePFNClassifier(**kw), target_encode_min_levels=te,
                                     skip_id_like=id_guard)


def _synthetic_like(X: pd.DataFrame, n_rows: int, rng) -> pd.DataFrame:
    """Random table with X's columns, dtypes, categories and per-column missing rate.

    Continuous numeric columns are Gaussian with the column's mean / std; integer and
    low-cardinality numeric columns and all other columns are drawn from the column's observed
    values, each distinct value at least once when n_rows allows it. The number of distinct
    values decides what the preprocessing keeps (constant columns are dropped, high-cardinality
    categoricals are target-encoded, ...), i.e. the tensor shapes of the timed run; a warmup on
    other shapes would leave shape-dependent first-call costs in the timed fit.
    """
    def _draw(observed, missing):
        """n_rows values from `observed` (in random order), every distinct value at least once
        among the non-missing rows if there are enough of them."""
        vals = rng.choice(observed.to_numpy(), n_rows)
        uniq = pd.unique(observed.to_numpy())
        slots = np.flatnonzero(~missing)
        if len(uniq) <= len(slots):
            vals[rng.choice(slots, len(uniq), replace=False)] = uniq
        return vals

    cols = {}
    for c in X.columns:
        s = X[c]
        observed = s.dropna()
        missing = rng.random(n_rows) < s.isna().mean()
        if s.isna().any() and not missing.any() and n_rows > 1:
            missing[rng.integers(n_rows)] = True   # keep "has missing values" (e.g. constant + NaN)
        need = min(observed.nunique(), n_rows - int(s.isna().any()))
        if (~missing).sum() < need:                # mostly-missing columns: room for every value
            missing[rng.choice(np.flatnonzero(missing), need - int((~missing).sum()),
                               replace=False)] = False
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if len(observed) == 0:
            cols[c] = pd.Series([s.iloc[0]] * n_rows, dtype=s.dtype)
        elif numeric and (pd.api.types.is_integer_dtype(s) or observed.nunique() <= 32):
            vals = pd.Series(_draw(observed, missing), dtype=s.dtype)
            cols[c] = vals.mask(missing) if missing.any() else vals
        elif numeric:
            sd = float(observed.std()) if len(observed) > 1 else 1.0
            vals = rng.normal(float(observed.mean()), sd if sd > 0 else 1.0, n_rows)
            if pd.api.types.is_integer_dtype(s):          # stay castable (e.g. unsigned dtypes)
                vals = np.clip(np.round(vals), observed.min(), observed.max())
            vals[missing] = np.nan
            cols[c] = pd.Series(vals).astype(s.dtype)
        else:                                             # categorical, string, bool, datetime
            vals = pd.Series(_draw(observed, missing), dtype=s.dtype)
            cols[c] = vals.mask(missing) if missing.any() else vals
    return pd.DataFrame(cols, columns=X.columns)


def cuda_sync() -> None:
    """Wait for queued GPU work, so it is timed in the phase that launched it."""
    import torch
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _warmup(model_kwargs, X_train, y_train, X_test, seed=0) -> None:
    """Untimed fit + predict on random data shaped exactly like the split (rows, columns, dtypes,
    categories, class frequencies). Do not shrink it: some kernels autotune per size bucket."""
    rng = np.random.default_rng(seed)
    X_fit = _synthetic_like(X_train, len(X_train), rng)
    X_pred = _synthetic_like(X_train, len(X_test), rng)
    y_fit = pd.Series(rng.permutation(np.asarray(y_train)), name=y_train.name)
    if isinstance(y_train.dtype, pd.CategoricalDtype):
        y_fit = y_fit.astype(y_train.dtype)
    t = time.perf_counter()
    try:
        model = make_model(model_kwargs).fit(X_fit, y_fit)
        model.predict(X_pred)
        model.predict_proba(X_pred)
        print(f"Warmup took {time.perf_counter() - t:.1f}s.", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"Warmup failed (ignored): {e}", flush=True)


def score(metric, task_type, y_test, y_pred, y_score, classes):
    """accuracy / roc_auc / log_loss. Probability columns are put in sorted label order first
    (sklearn's log_loss and multiclass roc_auc read them in that order)."""
    if metric == "accuracy":
        return accuracy_score(y_test, y_pred)
    order = np.argsort(np.asarray(classes), kind="stable")
    y_score = np.asarray(y_score)[:, order]
    classes = np.asarray(classes)[order]
    if metric == "log_loss":
        return log_loss(y_test, y_score, labels=list(classes))
    if metric != "roc_auc":
        raise ValueError(f"unsupported metric {metric!r}")
    classes = list(classes)
    if task_type == "binary":
        pos_label = sorted(np.unique(y_test))[-1]     # sklearn's positive class: largest label
        pos_col = classes.index(pos_label) if pos_label in classes else 1
        return roc_auc_score(y_test, y_score[:, pos_col])
    try:
        return roc_auc_score(y_test, y_score, average="macro", multi_class="ovo")
    except ValueError:
        # Classes missing from the test fold: score the present ones, renormalised.
        present = np.isin(classes, np.unique(y_test))
        y_score = y_score[:, present] / y_score[:, present].sum(axis=1, keepdims=True)
        if present.sum() == 2:
            return roc_auc_score(y_test, y_score[:, 1])
        return roc_auc_score(y_test, y_score, labels=np.asarray(classes)[present],
                             average="macro", multi_class="ovo")


def _split_worker(result_queue, model_name, model_kwargs, X_train, y_train, X_test, y_test,
                  task_type, info, warmup=True):
    """Fresh process per split: a CUDA error cannot affect later splits."""
    try:
        if warmup:
            _warmup(model_kwargs, X_train, y_train, X_test)
        model = make_model(model_kwargs)
        t = time.perf_counter()
        model.fit(X_train, y_train)
        cuda_sync()
        fit_time = time.perf_counter() - t
        t = time.perf_counter()
        y_pred = model.predict(X_test)
        cuda_sync()
        pred_time = time.perf_counter() - t
        y_score = model.predict_proba(X_test)
        scores = {}
        for metric in METRICS[task_type]:
            try:
                scores[metric] = score(metric, task_type, y_test, y_pred, y_score, model.classes_)
            except ValueError as e:
                print(f"{metric} failed: {e}", flush=True)
                scores[metric] = np.nan
        import torch
        hardware = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        row = {**info, "model": model_name, "fit_time": fit_time, "pred_time": pred_time,
               **scores, "hardware": hardware}
        print(f"fit {fit_time:.2f}s, predict {pred_time:.2f}s, {scores}", flush=True)
        result_queue.put(row)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", flush=True)
    result_queue.put(None)


def run_split(ctx, timeout, label, *args, **kwargs) -> dict | None:
    """_split_worker in a fresh process; its result row, or None on failure / timeout."""
    q = ctx.Queue()
    p = ctx.Process(target=_split_worker, args=(q, *args), kwargs=kwargs)
    p.start()
    row, deadline = None, time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"Timed out: {label}.", flush=True)
            break
        try:
            got = q.get(timeout=min(remaining, 30))
        except queue.Empty:
            if p.is_alive():
                continue
            print(f"Worker died: {label}.", flush=True)
            break
        if got is None:
            break
        row = got
    p.join(timeout=60)
    if p.is_alive():
        p.terminate()
        p.join()
    return row


def _merge_rows(rows, path: Path) -> None:
    """Merge rows into the CSV under a file lock (several runs may share one file); rows replace
    existing rows with the same (model, task_id, repeat, fold)."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        df = pd.read_csv(path) if path.exists() else pd.DataFrame()
        new = pd.DataFrame(rows)
        if not df.empty:
            old_keys = pd.MultiIndex.from_frame(df[RESULT_KEYS].astype(str))
            df = df[~old_keys.isin(pd.MultiIndex.from_frame(new[RESULT_KEYS].astype(str)))]
        tmp = path.with_suffix(path.suffix + ".tmp")
        pd.concat([df, new], ignore_index=True).to_csv(tmp, index=False)
        tmp.replace(path)


# ---------------------------------------------------------------------------------------------- #
#  Suite
# ---------------------------------------------------------------------------------------------- #

def evaluate(output: Path, model_name="FirePFN", model_kwargs=None, lite=False,
             task_indices=None, task_types=("binary", "multiclass"), split_timeout=1800,
             warmup=True) -> None:
    """Evaluate FirePFN on TabArena, resuming from `output` if it exists."""
    from tabarena.benchmark.task.openml import OpenMLTaskWrapper

    model_kwargs = dict(model_kwargs or {})
    output = Path(output)
    done = set()
    if output.exists():
        for _, r in pd.read_csv(output).iterrows():
            if all(m in r.index and pd.notna(r[m]) for m in METRICS.get(r["task_type"], [])):
                done.add((r["model"], r["task_id"], r["repeat"], r["fold"]))
        print(f"Resuming from {output}: {len(done)} complete splits.", flush=True)

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    for i_dataset, task_id in enumerate(get_task_ids()):
        if task_indices is not None and i_dataset not in task_indices:
            continue
        task = OpenMLTaskWrapper.from_task_id(task_id=task_id)
        task_type = task.problem_type
        if task_type not in task_types:
            continue
        q = task.task.get_dataset().qualities
        info = {"i_dataset": i_dataset, "task_id": task_id, "task_type": task_type,
                "n_samples": q["NumberOfInstances"], "n_features": q["NumberOfFeatures"],
                "n_classes": q["NumberOfClasses"]}
        if lite:
            n_repeats, n_folds = 1, 1
        else:
            n_repeats, n_folds, _ = task.get_split_dimensions()
            if info["n_samples"] >= 2500:
                n_repeats = min(n_repeats, 3)
        for repeat in range(n_repeats):
            for fold in range(n_folds):
                if (model_name, task_id, repeat, fold) in done:
                    continue
                label = f"task {i_dataset} ({task_id}), repeat {repeat}, fold {fold}"
                print(f"====== {label} ======", flush=True)
                X_train, y_train, X_test, y_test = task.get_train_test_split(repeat=repeat,
                                                                             fold=fold)
                row = run_split(ctx, split_timeout, label, model_name, model_kwargs, X_train,
                                y_train, X_test, y_test, task_type,
                                {**info, "repeat": repeat, "fold": fold,
                                 "n_train": len(X_train), "n_test": len(X_test)}, warmup=warmup)
                if row is not None:
                    _merge_rows([row], output)
                    done.add((model_name, task_id, repeat, fold))
    print(f"Results in {output} ({time.perf_counter() - t0:.0f}s).", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prefetch", help="download the suite into the OpenML cache")
    run = sub.add_parser("run", help="evaluate FirePFN (resumes from --output)")
    run.add_argument("--output", required=True, type=Path, help="result CSV")
    run.add_argument("--name", default="FirePFN", help="model name in the CSV")
    run.add_argument("--model-path", default=None, help="checkpoint (default: released weights)")
    run.add_argument("--n-estimators", type=int, default=2)
    run.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                     help="further FirePFNClassifier arguments, e.g. --set max_features=100")
    run.add_argument("--lite", action="store_true", help="TabArena-Lite: repeat 0, fold 0 only")
    run.add_argument("--tasks", type=int, nargs="+", default=None,
                     help="only these task positions in the suite (0-based)")
    run.add_argument("--task-types", nargs="+", default=["binary", "multiclass"],
                     choices=["binary", "multiclass"])
    run.add_argument("--split-timeout", type=int, default=1800, help="seconds per split")
    run.add_argument("--no-warmup", action="store_true")
    run.add_argument("--target-encode-min-levels", type=int, default=500,
                     help="target-encode categoricals with more levels than this (date-like kept)")
    run.add_argument("--no-target-encode", action="store_true",
                     help="ordinal-encode every categorical (protocol of the shipped results)")
    run.add_argument("--no-id-guard", action="store_true",
                     help="also target-encode entity-ID-like columns")
    args = ap.parse_args(argv)

    if args.cmd == "prefetch":
        prefetch()
        return
    kwargs = {"model_path": args.model_path, "n_estimators": args.n_estimators,
              "target_encode_min_levels": (None if args.no_target_encode
                                           else args.target_encode_min_levels),
              "id_guard": not args.no_id_guard,
              # protocol of the shipped results/: 100k-row context cap, no log(n) temperature caps
              # (--set max_context_rows=null --set encoder_temp_cap=65536 --set head_temp_cap=200000
              # gives the estimator's current defaults)
              "max_context_rows": 100_000, "encoder_temp_cap": None, "head_temp_cap": None}
    for kv in args.set:
        k, _, v = kv.partition("=")
        kwargs[k] = json.loads(v)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    evaluate(args.output, model_name=args.name, model_kwargs=kwargs, lite=args.lite,
             task_indices=args.tasks, task_types=tuple(args.task_types),
             split_timeout=args.split_timeout, warmup=not args.no_warmup)


if __name__ == "__main__":
    main()
