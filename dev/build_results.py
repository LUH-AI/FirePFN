"""Build results/ (shipped baseline + FIRE-PFN result CSVs) from the research repo's outputs.

    python dev/build_results.py /bigwork/nhwpmawe/hydrapfn

Benchmarks: TabArena, TALENT, BeyondArena, RamanBench. The research analysis
(hydrapfn/eval/bench/analysis_impute_rf.py) concatenates each benchmark's result files in a fixed
order and keeps the LAST row per (model, split); the same rows are kept here, so the release
analysis on results/<benchmark>/*.csv reproduces the research numbers.
FIRE-PFN = HydraPFN_131_e140_f_classif. Only the columns the analysis needs plus a few
descriptive ones are kept (no internal file names). Maintainer script; not part of the release.
"""
import sys
from pathlib import Path

import pandas as pd

RESEARCH = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "results"
FIRE = "HydraPFN_131_e140_f_classif"
BASELINES = ["CatBoost", "Inpriora", "KumoTabularSmall", "LightPFN1_5", "RandomForest",
             "SeldonMini", "TabDPT1_3", "TabICLv1", "TabICLv2", "TabPFN3_5_Fast", "TabPFNv2_5",
             "XGBoost"]
COLS = ["i_dataset", "task_id", "dataset", "task_type", "split_regime", "n_samples", "n_features",
        "n_classes", "n_train", "n_test", "repeat", "fold", "model", "fit_time", "pred_time",
        "accuracy", "roc_auc", "log_loss"]
SPLIT_MODEL = ["task_id", "repeat", "fold", "model"]
# release directory name -> research benchmark name
BENCHMARKS = {"tabarena": "tabarena_full", "talent": "talent", "beyondarena": "beyondarena",
              "ramanbench": "ramanbench"}

sys.path.insert(0, str(RESEARCH))
from hydrapfn.eval.bench.analysis_impute_rf import result_files  # noqa: E402

for name, research_name in BENCHMARKS.items():
    files = [f for f in result_files(research_name, RESEARCH / "output", 1) if f.exists()]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["model"].isin(BASELINES + [FIRE])]
    d = d.drop_duplicates(SPLIT_MODEL, keep="last")[[c for c in COLS if c in d.columns]]
    d = d.dropna(axis=1, how="all")  # e.g. TabArena has no dataset / split_regime column
    d["model"] = d["model"].replace({FIRE: "FIRE-PFN"})
    d = d.sort_values(["model", "i_dataset", "repeat", "fold"])
    missing = sorted(set(BASELINES + ["FIRE-PFN"]) - set(d["model"]))
    assert not missing, f"{name}: no results for {missing}"
    (OUT / name).mkdir(parents=True, exist_ok=True)
    d[d["model"] != "FIRE-PFN"].to_csv(OUT / name / "baselines.csv", index=False)
    d[d["model"] == "FIRE-PFN"].to_csv(OUT / name / "fire-pfn.csv", index=False)
    print(f"{name}:", d.groupby("model").size().to_dict())

# Runtime scaling (2026-11-21 grid): baselines from f{F}_<model>.csv, FIRE-PFN from the
# merged-code reruns merged_f{F}_hydrapfn_131_e140.csv (as scripts/plot_runtime_scaling_2611.py).
rt_dir = RESEARCH / "output/runtime_scaling_2611"
RT_COLS = ["model", "n_train", "n_features", "n_classes", "n_test", "status", "error",
           "warmup_time", "roc_auc", "n_repeats", "fit_time", "pred_time", "total_time",
           "total_time_min", "peak_gpu_mem_gb", "n_cpus", "stop_reason", "context_cap_rows"]
frames = []
for f in sorted(rt_dir.glob("*.csv")):
    b = f.stem
    if "mf100" in b or ("hydrapfn_131_e140" in b and not b.startswith("merged")):
        continue
    frames.append(pd.read_csv(f))
rt = pd.concat(frames, ignore_index=True)
rt["model"] = rt["model"].replace({FIRE: "FIRE-PFN"})
rt = rt[rt["model"].isin(BASELINES + ["FIRE-PFN"])]
rt["context_cap_rows"] = rt["context_cap_rows"].astype("Int64")   # NaN-padded concat -> float
rt = rt[[c for c in RT_COLS if c in rt.columns]].sort_values(["model", "n_features", "n_train"])
(OUT / "runtime").mkdir(parents=True, exist_ok=True)
rt[rt["model"] != "FIRE-PFN"].to_csv(OUT / "runtime/baselines.csv", index=False)
rt[rt["model"] == "FIRE-PFN"].to_csv(OUT / "runtime/fire-pfn.csv", index=False)
print("runtime:", rt.groupby(["model", "n_features"]).size().unstack().to_string())
