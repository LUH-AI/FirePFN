"""Release analysis on results/<benchmark> == research analysis (FIRE-PFN = HydraPFN_135_final)?

    python dev/check_analysis.py /bigwork/nhwpmawe/hydrapfn OUTDIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
REL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(REL))
import hydrapfn.eval.bench.analysis_impute_rf as R  # noqa: E402
from hydrapfn.eval.bench.parse_results import load_results as r_load, aggregate_results as r_agg  # noqa: E402
from hydrapfn.eval.bench.plots.plot_improvability import (  # noqa: E402
    add_error_column as r_err, improvability_leaderboard as r_board)

from firepfn.eval import analysis as A  # noqa: E402

BASE = ["CatBoost", "Inpriora", "KumoTabularSmall", "LightPFN1_5", "RandomForest", "SeldonMini",
        "TabDPT1_3", "TabICLv1", "TabICLv2", "TabPFN3_5_Fast", "TabPFNv2_5", "XGBoost"]

BENCHMARKS = {"tabarena": "tabarena_full", "talent": "talent", "beyondarena": "beyondarena",
              "ramanbench": "ramanbench"}


def cmp(a, b, keys, name):
    a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    cols = [c for c in a.columns if c in b.columns and c not in keys
            and pd.api.types.is_numeric_dtype(a[c])]
    ok = len(a) == len(b) and (a[keys].astype(str).values == b[keys].astype(str).values).all()
    worst = max(float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))
                      if len(a) and not (a[c].isna().all() and b[c].isna().all()) else 0.0)
                for c in cols) if ok else float("nan")
    nan_same = ok and all((a[c].isna().values == b[c].isna().values).all() for c in cols)
    print(f"{name:20s} rows {len(a)} vs {len(b)}, keys equal {ok}, NaN pattern equal {nan_same}, "
          f"max|diff| {worst:.3e} over {cols}")
    return ok and nan_same and worst < 1e-12


def check(name, research_name):
    print(f"========== {name}")
    files = [f for f in R.result_files(research_name, RESEARCH / "output", 1) if f.exists()]
    files += sorted((RESEARCH / "output").glob(f"{research_name}_135_final_1est.csv"))
    files += sorted((RESEARCH / "output").glob(f"{research_name}_135_final_1est_shard*.csv"))
    raw = r_load(files + sorted((RESEARCH / "output").glob(f"{research_name}_135_final_treestd_1est.csv"))
                 + sorted((RESEARCH / "output").glob(f"relfinal_{research_name}_135_final_treestd_shard*.csv")))
    raw["model"] = raw["model"].replace({"HydraPFN_135_final_tree_std": "HydraPFN_135_final"})
    raw = raw.drop_duplicates(["task_id", "repeat", "fold", "model"], keep="last")  # tree rows last
    raw = raw[raw["model"].isin(BASE + ["HydraPFN_135_final"])]
    raw["model"] = raw["model"].replace({"HydraPFN_135_final": "FIRE-PFN"})
    raw = r_err(raw)
    r_imp, r_rep = R.impute_missing_splits(raw, "RandomForest", R.METRIC, verbose=False)
    r_imp, _ = R.restrict_runtime_to_common_tasks(r_imp, verbose=False)
    r_b = r_board(r_imp).merge(r_rep[["model", "imputed_splits", "imputed_pct"]], on="model")
    r_a = r_agg(r_imp)

    rel_files = sorted((REL / "results" / name).glob("*.csv"))
    A.run_benchmark(rel_files, OUT / name)  # CLI path, writes tables + plots
    n_b = pd.read_csv(OUT / name / "leaderboard.csv")
    n_rep = pd.read_csv(OUT / name / "imputation_report.csv")
    n_imp, _ = A.impute_missing_splits(A.add_error_column(A.load_results(rel_files)),
                                       "RandomForest", A.METRIC, verbose=False)
    n_imp, _ = A.restrict_runtime_to_common_tasks(n_imp, verbose=False)
    n_a = A.aggregate_results(n_imp)

    # Score columns: release (bencheval) == research analysis. Times differ by design (the research
    # analysis normalises by n_samples), so they are checked separately against a direct computation.
    score_cols = ["model", "improvability", "mean_roc_auc", "n_tasks", "imputed_splits", "imputed_pct"]
    ok = cmp(r_b[score_cols], n_b[score_cols], ["model"], "leaderboard (scores)")
    ok &= cmp(r_rep, n_rep, ["model"], "imputation report")
    score_agg = ["i_dataset", "task_id", "task_type", "n_samples", "n_features", "n_classes",
                 "model", "accuracy", "roc_auc", "std_accuracy", "std_roc_auc"]
    ok &= cmp(r_a[score_agg], n_a[score_agg], ["task_id", "model"], "per-task aggregates (scores)")
    # Runtimes: independently from the raw rows (per-1K times of tabarena.ai, common tasks only).
    raw_rel = pd.concat([pd.read_csv(f) for f in rel_files]).drop_duplicates(
        ["task_id", "repeat", "fold", "model"], keep="last")
    raw_rel["tr"] = raw_rel["fit_time"] * 1000 / raw_rel["n_train"]
    raw_rel["te"] = raw_rel["pred_time"] * 1000 / raw_rel["n_test"]
    own = n_imp[~n_imp["imputed"]][["task_id", "repeat", "fold", "model"]]
    common = n_imp.loc[n_imp["time_train_s_per_1K"].notna(), "task_id"].unique()
    own = own[own["task_id"].isin(common)].merge(raw_rel, on=["task_id", "repeat", "fold", "model"])
    med = own.groupby(["task_id", "model"])[["tr", "te"]].mean().groupby("model").median()
    for col, ref in (("median_time_train_s_per_1K", "tr"), ("median_time_infer_s_per_1K", "te")):
        d = float((n_b.set_index("model")[col] - med[ref]).abs().max())
        print(f"{col:30s} release vs independent pandas: max|diff| {d:.2e}")
        ok &= d < 1e-9
    print(n_b.drop(columns=["elo+", "elo-", "improvability+", "improvability-"]).to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"### {name} ANALYSIS EQUIVALENCE", "PASS" if ok else "FAIL")
    return ok


results = {n: check(n, r) for n, r in BENCHMARKS.items()}
print("### ANALYSIS EQUIVALENCE", "PASS" if all(results.values()) else f"FAIL {results}")

A.main(["runtime", "--results", *map(str, sorted((REL / "results/runtime").glob("*.csv"))),
        "--out", str(OUT / "runtime")])
