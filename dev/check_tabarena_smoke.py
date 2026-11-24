"""TabArena-Lite smoke run of the release runner vs. the shipped FIRE-PFN rows (same splits).

    python dev/check_tabarena_smoke.py RUN_CSV

The shipped rows use ordinal encoding only: run with --no-target-encode, or on tasks without
categoricals of more than 500 levels.
"""
import sys
from pathlib import Path

import pandas as pd

new = pd.read_csv(sys.argv[1])
ref = pd.read_csv(Path(__file__).resolve().parents[1] / "results/tabarena/fire-pfn.csv")
m = new.merge(ref, on=["task_id", "repeat", "fold"], suffixes=("", "_paper"))
cols = ["i_dataset", "task_id", "task_type", "roc_auc", "roc_auc_paper", "accuracy", "accuracy_paper",
        "fit_time", "fit_time_paper", "pred_time", "pred_time_paper"]
print(m[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
d = (m["roc_auc"] - m["roc_auc_paper"]).abs().max()
print(f"### {len(m)} splits, max |dAUC| vs paper rows = {d:.2e}", "PASS" if d < 5e-3 else "CHECK")
