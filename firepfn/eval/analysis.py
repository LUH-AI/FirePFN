# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Leaderboard, tables and plots from result CSVs (one row per model and split).

Benchmarks (``benchmark``; TabArena, TALENT, BeyondArena, RamanBench -- same protocol for all):
every result CSV given is loaded (later files win on duplicate (model, split) rows); a split is
one (task, repeat, fold). A model without a valid ROC AUC /
TabArena error on a split (crash, timeout, class limit) gets the reference model's
(RandomForest's) scores for that split -- the usual convention of TabArena-style leaderboards --
and the imputation counts are reported. Runtimes are compared only on the tasks every model ran
itself. The leaderboard (improvability, Elo, win rate, mean rank, with bootstrap intervals) is
computed by TabArena's own ``bencheval`` package; runtimes follow tabarena.ai: median over tasks
of the train time per 1K training rows and of the inference time per 1K test rows. Outputs:
leaderboard (CSV + LaTeX), imputation report, per-task coverage and the plots.

Runtime (``runtime``): the time / memory scaling grid from the runtime CSVs.

    python -m firepfn.eval.analysis benchmark --results results/tabarena/*.csv --out out/tabarena
    python -m firepfn.eval.analysis benchmark --results results/talent/*.csv --out out/talent
    python -m firepfn.eval.analysis runtime --results results/runtime/*.csv --out out/runtime
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_KEY = ["task_id", "repeat", "fold"]
# Valid on every kept split: ROC AUC and TabArena's error (1 - AUC binary, log loss multiclass).
METRIC = ["roc_auc", "error"]
SCORE_COLS = ["accuracy", "roc_auc", "log_loss", "error"]
# As on tabarena.ai: fit time per 1K training rows and predict time per 1K test rows.
TIME_COLS = ["time_train_s_per_1K", "time_infer_s_per_1K"]
RUN_COLS = ["n_estimators", "hardware", "metric"]


# ---------------------------------------------------------------------------------------------- #
#  Loading
# ---------------------------------------------------------------------------------------------- #

def load_results(files) -> pd.DataFrame:
    """Concatenate result CSVs and add the per-1K times of tabarena.ai: fit time per 1K training
    rows (n_train) and predict time per 1K test rows (n_test). Without n_train / n_test columns
    all rows of the task count (a warning is printed)."""
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not {"n_train", "n_test"} <= set(df.columns) or df[["n_train", "n_test"]].isna().any().any():
        print("WARNING: n_train / n_test missing in the results; per-1K times use n_samples.")
        n_train = n_test = df["n_samples"]
    else:
        n_train, n_test = df["n_train"], df["n_test"]
    df["time_train_s_per_1K"] = df["fit_time"] * 1000 / n_train
    df["time_infer_s_per_1K"] = df["pred_time"] * 1000 / n_test
    return df.drop(columns=["fit_time", "pred_time"])


def add_error_column(df: pd.DataFrame) -> pd.DataFrame:
    """TabArena's per-split error: 1 - ROC AUC (binary), log loss (multiclass)."""
    df = df.copy()
    err = pd.Series(np.nan, index=df.index)
    binary, multiclass = df["task_type"] == "binary", df["task_type"] == "multiclass"
    err[binary] = 1 - df.loc[binary, "roc_auc"]
    if "log_loss" in df.columns:
        err[multiclass] = df.loc[multiclass, "log_loss"]
    df["error"] = err
    return df


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds, then mean (and std) over repeats, per task and model."""
    info = ["i_dataset", "task_id", "task_type", "n_samples", "n_features", "n_classes"]
    cols = ["accuracy", "roc_auc", *TIME_COLS]
    per_repeat = df.groupby(info + ["repeat", "model"])[cols].mean().reset_index()
    g = per_repeat.groupby(info + ["model"])[cols]
    return g.mean().join(g.std().add_prefix("std_")).reset_index()


# ---------------------------------------------------------------------------------------------- #
#  Missing splits
# ---------------------------------------------------------------------------------------------- #

def impute_missing_splits(df, reference="RandomForest", metric=METRIC, verbose=True):
    """Fill every (split, model) without a valid `metric` with the reference model's scores
    (score columns copied as a whole; runtimes NaN). Splits where the reference itself has no
    valid value are dropped for all models.

    Returns (df with one row per (split, model) and an `imputed` column, per-model report)."""
    metrics = [metric] if isinstance(metric, str) else list(metric)
    if reference not in set(df["model"]):
        raise ValueError(f"reference model {reference!r} not in the results")
    df = df.drop_duplicates(SPLIT_KEY + ["model"], keep="last").copy()
    df["imputed"] = False
    time_cols = [c for c in TIME_COLS if c in df.columns]
    run_cols = [c for c in RUN_COLS if c in df.columns]

    all_splits = df.set_index(SPLIT_KEY).index.unique()
    ref = df[df["model"] == reference].set_index(SPLIT_KEY)
    ref_ok = ref[ref[metrics].notna().all(axis=1)]
    no_ref = all_splits.difference(ref_ok.index)
    df = df[~df.set_index(SPLIT_KEY).index.isin(no_ref)]
    target = ref_ok.index

    parts, rows = [], []
    for m in sorted(df["model"].unique()):
        dm = df[df["model"] == m].set_index(SPLIT_KEY)
        valid = dm[dm[metrics].notna().all(axis=1)].index
        need = target.difference(valid)
        new = ref_ok.loc[need].copy()
        new["model"] = m
        new[time_cols] = np.nan
        for c in run_cols:
            new[c] = None if c == "hardware" else np.nan
        new["imputed"] = True
        parts += [dm.loc[valid].reset_index(), new.reset_index()]
        need_tasks = need.get_level_values("task_id").unique()
        rows.append({
            "model": m, "imputed_splits": len(need),
            "missing_row": len(need.difference(dm.index)),
            "invalid_metric": len(need.intersection(dm.index)), "splits": len(target),
            "imputed_pct": 100 * len(need) / len(target) if len(target) else 0.0,
            "tasks_affected": len(need_tasks),
            "tasks_fully_imputed": int(sum(
                (need.get_level_values("task_id") == t).sum()
                == (target.get_level_values("task_id") == t).sum() for t in need_tasks))})
    out = pd.concat(parts, ignore_index=True)
    out = out[[c for c in df.columns if c in out.columns]]
    report = pd.DataFrame(rows).sort_values(["imputed_splits", "model"], ascending=[False, True])

    if verbose:
        print(f"Imputation with {reference} on {metrics}: {len(target)}/{len(all_splits)} splits "
              f"({target.get_level_values('task_id').nunique()} tasks).")
        if len(no_ref):
            print(f"  {len(no_ref)} split(s) dropped for all models ({reference} has no valid "
                  "value there).")
        for r in report[report["imputed_splits"] > 0].itertuples():
            print(f"  {r.model:30s} {r.imputed_splits:5d} imputed splits ({r.imputed_pct:.1f}%), "
                  f"{r.tasks_affected} tasks")
    return out, report


def restrict_runtime_to_common_tasks(df, verbose=True):
    """Runtimes -> NaN outside the tasks every model ran itself (no imputed split for any model),
    so all runtime aggregates cover the same tasks. Scores are untouched."""
    tasks = df["task_id"].unique()
    has_imputed = set(df.loc[df["imputed"], "task_id"].unique())
    common = [t for t in tasks if t not in has_imputed]
    out = df.copy()
    out.loc[~out["task_id"].isin(common), [c for c in TIME_COLS if c in out.columns]] = np.nan
    if verbose:
        print(f"Runtimes over the {len(common)}/{len(tasks)} tasks every model ran itself.")
    return out, common


def drop_mostly_imputed(df, report, max_pct):
    too_many = report.loc[report["imputed_pct"] > max_pct, "model"].tolist()
    if too_many:
        print(f"Dropped (> {max_pct:g}% of splits imputed): {', '.join(too_many)}")
    return df[~df["model"].isin(too_many)], report[~report["model"].isin(too_many)]


def split_coverage(df_all, df_kept) -> pd.DataFrame:
    """Per task: splits in the results vs. splits kept."""
    info = [c for c in ["i_dataset", "task_type", "n_samples", "n_features", "n_classes"]
            if c in df_all.columns]
    total = df_all.drop_duplicates(SPLIT_KEY).groupby("task_id").size().rename("splits_total")
    kept = df_kept.drop_duplicates(SPLIT_KEY).groupby("task_id").size().rename("splits_kept")
    rep = (df_all.drop_duplicates("task_id").set_index("task_id")[info]
           .join(kept, how="inner").join(total))
    rep["fraction_kept"] = rep["splits_kept"] / rep["splits_total"]
    return rep.sort_values(["fraction_kept"]).reset_index()


# ---------------------------------------------------------------------------------------------- #
#  Leaderboard
# ---------------------------------------------------------------------------------------------- #

def improvability_leaderboard(df, reference="RandomForest", bootstrap_seed=0) -> pd.DataFrame:
    """TabArena leaderboard from TabArena's ``bencheval`` package: improvability (per (model,
    task) mean error over splits; 1 - best_error / error, averaged over tasks, in %), Elo
    (calibrated to 1000 for `reference`), win rate and mean rank, with 95% bootstrap intervals
    (``elo+/-``, ``improvability+/-``), plus the mean ROC AUC and the mean / median over tasks of
    the train time per 1K training rows and the inference time per 1K test rows. Runtimes are
    aggregated here, exactly as bencheval does (mean over splits per task, then mean / median over
    tasks), because they are missing (NaN) on imputed splits and bencheval requires dense columns."""
    try:
        from bencheval.tabarena import TabArena
    except ImportError as e:  # pragma: no cover
        raise ImportError("the leaderboard needs bencheval: pip install \"bencheval @ git+https://"
                          "github.com/autogluon/tabarena.git@1a394bd1d4e656c2834ac0b3c4cf0db9ed105400"
                          "#subdirectory=bencheval\"") from e
    time_cols = [c for c in TIME_COLS if c in df.columns]
    d = df.rename(columns={"model": "method", "task_id": "task", "error": "metric_error"})
    d = d.assign(seed=d["repeat"].astype(str) + "_" + d["fold"].astype(str))
    d = d[["method", "task", "seed", "metric_error"]]
    # Runtimes are aggregated below with pandas, not by bencheval: they are NaN on imputed splits
    # and outside the common tasks, and bencheval rejects NaN in aggregation columns. Same
    # aggregate as bencheval's (mean over splits per task, then mean / median over tasks).
    bench = TabArena(method_col="method", task_col="task", error_col="metric_error",
                     columns_to_agg_extra=[], seed_column="seed")
    np.random.seed(bootstrap_seed)   # the bootstrap intervals
    lb = bench.leaderboard(d, average_seeds=True, include_elo=True, include_winrate=True,
                           include_improvability=True,
                           elo_kwargs={"calibration_framework": reference, "calibration_elo": 1000})
    keep = ["elo", "elo+", "elo-", "rank", "winrate", "improvability", "improvability+",
            "improvability-"]
    board = lb[[c for c in keep if c in lb.columns]].copy()
    if time_cols:
        task_times = df.groupby(["task_id", "model"])[time_cols].mean()
        board = board.join(task_times.groupby("model").mean()).join(
            task_times.groupby("model").median().add_prefix("median_"))
    for c in ("improvability", "improvability+", "improvability-"):
        board[c] *= 100
    board = board.rename(columns={"rank": "mean_rank"})
    per_task = df.groupby(["task_id", "model"])[["roc_auc", *time_cols]].mean().reset_index()
    g = per_task.groupby("model")
    extra = pd.concat([g.agg(mean_roc_auc=("roc_auc", "mean"), n_tasks=("task_id", "nunique")),
                       g[time_cols].mean(), g[time_cols].median().add_prefix("median_")], axis=1)
    board = board.join(extra)
    board.index.name = "model"
    return board.sort_values("improvability").reset_index()


def leaderboard_latex(board: pd.DataFrame) -> str:
    cols = {"model": "Method", "elo": "Elo $\\uparrow$",
            "improvability": "Improvability (\\%) $\\downarrow$",
            "mean_roc_auc": "ROC AUC $\\uparrow$",
            "median_time_train_s_per_1K": "Train time (s / 1K) $\\downarrow$",
            "median_time_infer_s_per_1K": "Predict time (s / 1K) $\\downarrow$",
            "imputed_pct": "Imputed (\\%)"}
    t = board[[c for c in cols if c in board.columns]].rename(columns=cols)
    return t.to_latex(index=False, float_format=lambda v: f"{v:.3g}", escape=False)


# ---------------------------------------------------------------------------------------------- #
#  CLI
# ---------------------------------------------------------------------------------------------- #

def run_benchmark(files, out: Path, reference="RandomForest", max_imputed_pct=None,
                 exclude=(), runtime_tasks="common"):
    from firepfn.eval import plots

    raw = load_results(files)
    raw = raw[~raw["model"].isin(exclude)]
    raw = add_error_column(raw)
    imp, report = impute_missing_splits(raw, reference, METRIC)
    if max_imputed_pct is not None:
        imp, report = drop_mostly_imputed(imp, report, max_imputed_pct)
    if runtime_tasks == "common":
        imp, _ = restrict_runtime_to_common_tasks(imp)
    agg = aggregate_results(imp)

    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "imputation_report.csv", index=False)
    split_coverage(raw, imp).to_csv(out / "split_coverage.csv", index=False)
    board = improvability_leaderboard(imp, reference)
    board = board.merge(report[["model", "imputed_splits", "imputed_pct"]], on="model", how="left")
    board.to_csv(out / "leaderboard.csv", index=False)
    (out / "leaderboard.tex").write_text(leaderboard_latex(board))
    with pd.option_context("display.width", 200):
        print(board.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    plots.performance_bars(agg, "roc_auc", out)
    for c in TIME_COLS:
        plots.performance_bars(agg, c, out)
    plots.per_dataset_bars(agg, "roc_auc", out)
    for c in TIME_COLS:
        plots.pareto_front(agg, "roc_auc", c, out)
    for c in TIME_COLS:
        plots.improvability_vs_time(board, c, out)
    print(f"Outputs in {out}/")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ta = sub.add_parser("benchmark", aliases=["tabarena"],
                        help="leaderboard, tables and plots of one benchmark")
    ta.add_argument("--results", nargs="+", required=True, type=Path,
                    help="result CSVs (later files win on duplicate rows)")
    ta.add_argument("--out", required=True, type=Path)
    ta.add_argument("--reference", default="RandomForest", help="model that fills missing splits")
    ta.add_argument("--exclude", nargs="*", default=[], help="models to leave out")
    ta.add_argument("--max-imputed-pct", type=float, default=None,
                    help="leave out models with more imputed splits than this (%%)")
    ta.add_argument("--runtime-tasks", choices=["common", "own"], default="common")
    rt = sub.add_parser("runtime", help="time / memory scaling plots")
    rt.add_argument("--results", nargs="+", required=True, type=Path)
    rt.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    if args.cmd in ("benchmark", "tabarena"):
        run_benchmark(args.results, args.out, args.reference, args.max_imputed_pct, args.exclude,
                      args.runtime_tasks)
    else:
        from firepfn.eval import plots
        plots.runtime_scaling(args.results, args.out)


if __name__ == "__main__":
    main()
