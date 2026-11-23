"""Release analysis on results/tabarena == research analysis (FIRE-PFN = 131 e140)?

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

# research
files = [f for f in R.result_files("tabarena_full", RESEARCH / "output", 1) if f.exists()]
raw = r_load(files)
raw = raw[raw["model"].isin(BASE + ["HydraPFN_131_e140_f_classif"])]
raw["model"] = raw["model"].replace({"HydraPFN_131_e140_f_classif": "FIRE-PFN"})
raw = r_err(raw)
r_imp, r_rep = R.impute_missing_splits(raw, "RandomForest", R.METRIC, verbose=False)
r_imp, _ = R.restrict_runtime_to_common_tasks(r_imp, verbose=False)
r_b = r_board(r_imp).merge(r_rep[["model", "imputed_splits", "imputed_pct"]], on="model")
r_a = r_agg(r_imp)

# release (CLI path, writes tables + plots)
A.run_tabarena(sorted((REL / "results/tabarena").glob("*.csv")), OUT / "tabarena")
n_b = pd.read_csv(OUT / "tabarena/leaderboard.csv")
n_rep = pd.read_csv(OUT / "tabarena/imputation_report.csv")
raw2 = A.add_error_column(A.load_results(sorted((REL / "results/tabarena").glob("*.csv"))))
n_imp, _ = A.impute_missing_splits(raw2, "RandomForest", A.METRIC, verbose=False)
n_imp, _ = A.restrict_runtime_to_common_tasks(n_imp, verbose=False)
n_a = A.aggregate_results(n_imp)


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


ok = cmp(r_b, n_b, ["model"], "leaderboard")
ok &= cmp(r_rep, n_rep, ["model"], "imputation report")
ok &= cmp(r_a, n_a, ["task_id", "model"], "per-task aggregates")
print(r_b.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print("### ANALYSIS EQUIVALENCE", "PASS" if ok else "FAIL")

A.main(["runtime", "--results", *map(str, sorted((REL / "results/runtime").glob("*.csv"))),
        "--out", str(OUT / "runtime")])
