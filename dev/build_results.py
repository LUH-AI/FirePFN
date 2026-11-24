"""Build results/ (shipped baseline + FIRE-PFN result CSVs) from the research repo's outputs.

    python dev/build_results.py /bigwork/nhwpmawe/hydrapfn

Benchmarks: TabArena, TALENT, BeyondArena, RamanBench. The research analysis
(hydrapfn/eval/bench/analysis_impute_rf.py) concatenates each benchmark's result files in a fixed
order and keeps the LAST row per (model, split); the same rows are kept here, so the release
analysis on results/<benchmark>/*.csv reproduces the research numbers.
FIRE-PFN = HydraPFN_135_final (135 e250 with the release defaults: f_classif_sub, te500 + ID guard,
100k context cap, softmax temperature 1.0); its files are not in the research analysis's file list
and are added here (fire_files). On the tasks with more than 10 classes (TALENT 12, BeyondArena 3,
RamanBench 5; none in TabArena) the rows of HydraPFN_135_final_ecoc (ECOC many-class strategy, the
release default) replace those of HydraPFN_135_final (the earlier many-class strategy). Only the columns the analysis needs plus a few
descriptive ones are kept (no internal file names). Maintainer script; not part of the release.
"""
import sys
from pathlib import Path

import pandas as pd

RESEARCH = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "results"
FIRE = "HydraPFN_135_final"
FIRE_ECOC = "HydraPFN_135_final_ecoc"      # same model, ECOC above 10 classes (release default)
FIRE_RT = "HydraPFN_135_e130_final_nocap"   # runtime grid: same architecture + inference config, no cap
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


def fire_files(research_name, out_dir):
    """HydraPFN_135_final result files (TabArena / TALENT 3 shards, BeyondArena 4, RamanBench 1)."""
    return sorted(out_dir.glob(f"{research_name}_135_final_1est.csv")) + \
        sorted(out_dir.glob(f"{research_name}_135_final_1est_shard*.csv"))


def tabarena_split_sizes(task_ids):
    """n_train / n_test of every TabArena (task, repeat, fold) from the OpenML splits (offline cache:
    run `python -m firepfn.eval.tabarena prefetch` once). The TabArena result rows carry only the
    total n_samples; tabarena.ai normalises train time by n_train and inference time by n_test."""
    import openml
    rows = []
    for t in sorted(task_ids):
        task = openml.tasks.get_task(int(t), download_splits=True, download_data=False,
                                     download_qualities=False, download_features_meta_data=False)
        n_repeats, n_folds, _ = task.get_split_dimensions()
        for r in range(n_repeats):
            for f in range(n_folds):
                tr, te = task.get_train_test_split_indices(repeat=r, fold=f)
                rows.append({"task_id": int(t), "repeat": r, "fold": f,
                             "n_train": len(tr), "n_test": len(te)})
    return pd.DataFrame(rows)


def ecoc_files(research_name, out_dir):
    return sorted(out_dir.glob(f"{research_name}_135_final_ecoc_1est.csv"))


for name, research_name in BENCHMARKS.items():
    files = [f for f in result_files(research_name, RESEARCH / "output", 1) if f.exists()]
    files += fire_files(research_name, RESEARCH / "output")
    frames = [pd.read_csv(f) for f in files]
    for f in ecoc_files(research_name, RESEARCH / "output"):    # last: wins over the earlier rows
        e = pd.read_csv(f)
        frames.append(e.assign(model=e["model"].replace({FIRE_ECOC: FIRE})))
    d = pd.concat(frames, ignore_index=True)
    d = d[d["model"].isin(BASELINES + [FIRE])]
    d = d.drop_duplicates(SPLIT_MODEL, keep="last")[[c for c in COLS if c in d.columns]]
    d = d.dropna(axis=1, how="all")  # e.g. TabArena has no dataset / split_regime column
    d["model"] = d["model"].replace({FIRE: "FIRE-PFN"})
    if "n_train" not in d.columns:                       # TabArena
        d = d.merge(tabarena_split_sizes(d["task_id"].unique()), on=["task_id", "repeat", "fold"],
                    how="left", validate="many_to_one")
        assert d[["n_train", "n_test"]].notna().all().all(), "split sizes missing"
    d = d.sort_values(["model", "i_dataset", "repeat", "fold"])
    missing = sorted(set(BASELINES + ["FIRE-PFN"]) - set(d["model"]))
    assert not missing, f"{name}: no results for {missing}"
    (OUT / name).mkdir(parents=True, exist_ok=True)
    d[d["model"] != "FIRE-PFN"].to_csv(OUT / name / "baselines.csv", index=False)
    d[d["model"] == "FIRE-PFN"].to_csv(OUT / name / "fire-pfn.csv", index=False)
    print(f"{name}:", d.groupby("model").size().to_dict())

# Runtime scaling (2026-11-21 grid): baselines from f{F}_<model>.csv, FIRE-PFN from
# f{F}_hydrapfn_135_e130_final_nocap.csv (135 at epoch 130, release inference config without the
# context cap; timing does not depend on the weights, the e250 checkpoint has the same architecture).
rt_dir = RESEARCH / "output/runtime_scaling_2611"
RT_COLS = ["model", "n_train", "n_features", "n_classes", "n_test", "status", "error",
           "warmup_time", "roc_auc", "n_repeats", "fit_time", "pred_time", "total_time",
           "total_time_min", "peak_gpu_mem_gb", "n_cpus", "stop_reason", "context_cap_rows"]
frames = []
for f in sorted(rt_dir.glob("*.csv")):
    b = f.stem
    if "hydrapfn" in b and not b.endswith("hydrapfn_135_e130_final_nocap"):
        continue
    frames.append(pd.read_csv(f))
rt = pd.concat(frames, ignore_index=True)
rt["model"] = rt["model"].replace({FIRE_RT: "FIRE-PFN"})
rt = rt[rt["model"].isin(BASELINES + ["FIRE-PFN"])]
rt["context_cap_rows"] = rt["context_cap_rows"].astype("Int64")   # NaN-padded concat -> float
rt = rt[[c for c in RT_COLS if c in rt.columns]].sort_values(["model", "n_features", "n_train"])
(OUT / "runtime").mkdir(parents=True, exist_ok=True)
rt[rt["model"] != "FIRE-PFN"].to_csv(OUT / "runtime/baselines.csv", index=False)
rt[rt["model"] == "FIRE-PFN"].to_csv(OUT / "runtime/fire-pfn.csv", index=False)
print("runtime:", rt.groupby(["model", "n_features"]).size().unstack().to_string())
