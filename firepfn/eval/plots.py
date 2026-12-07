# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Plots of the paper: TabArena performance / runtime / improvability, runtime scaling grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GRAY_DARK, GRAY_MID, GRAY_LIGHT = "#6f6d68", "#9a9893", "#b9b7b1"
ALPHA = 0.7

# Result-CSV model name -> (display name, color, marker, line style, group); group "fm" =
# foundation models, "sub" = methods that subsample the context, "cpu" = CPU tree models.
STYLE = {
    "FirePFN":           ("FirePFN (ours)",         "#2a78d6", "o", "-",  "fm"),
    "TabPFN3_5_Fast":    ("TabPFN 3.5 Fast",        "#eb6834", "s", "-",  "fm"),
    "TabICLv2":          ("TabICLv2",               "#1baf7a", "^", "-",  "fm"),
    "Inpriora":          ("Inpriora",               "#eda100", "D", "-",  "fm"),
    "TabDPT1_3":         ("TabDPT 1.3",             "#e87ba4", "v", "-",  "fm"),
    "KumoTabularSmall":  ("Kumo-Tabular Small",     "#008300", "P", "-",  "fm"),
    "TabPFNv2_5":        ("TabPFNv2.5",             "#6250d6", "X", "-",  "fm"),
    "TabICLv1":          ("TabICLv1",               "#8fd0b6", "<", "-",  "fm"),
    "SeldonMini":        ("Seldon-Mini",            GRAY_DARK, "h", "--", "sub"),
    "LightPFN1_5":       ("LightPFN 1.5",           GRAY_MID,  "p", "--", "sub"),
    "CatBoost":          ("CatBoost",               GRAY_DARK, "<", ":",  "cpu"),
    "XGBoost":           ("XGBoost",                GRAY_MID,  ">", ":",  "cpu"),
    "RandomForest":      ("RandomForest",           GRAY_LIGHT, "*", ":", "cpu"),
}
SUBSAMPLE_NOTE = {"SeldonMini": " (subsamples to 200k)", "LightPFN1_5": " (subsamples to 20k)"}
CPU_NOTE = " (CPU)"


def display_name(model: str) -> str:
    return STYLE[model][0] if model in STYLE else model


class _Palette(dict):
    """Display name -> color; unknown methods get tab10/tab20 colors, stable once assigned."""

    def __init__(self):
        super().__init__({s[0]: s[1] for s in STYLE.values()})
        used = {mcolors.to_hex(c) for c in self.values()}
        cands = list(colormaps["tab10"].colors) + list(colormaps["tab20"].colors)
        self._free = [c for c in dict.fromkeys(mcolors.to_hex(c) for c in cands) if c not in used]
        self._next = 0

    def __missing__(self, key):
        self[key] = self._free[self._next % len(self._free)]
        self._next += 1
        return self[key]


PALETTE = _Palette()


def _named(df):
    df = df.copy()
    df["model"] = df["model"].map(display_name)
    return df


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Figure saved to {out / name}.png")


def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------------------------------------- #
#  TabArena
# ---------------------------------------------------------------------------------------------- #

def performance_bars(agg: pd.DataFrame, metric: str, out: Path):
    """Mean over tasks of `metric` per method, error bar = mean std over repeats."""
    d = _named(agg).groupby("model")[[metric, f"std_{metric}"]].mean().reset_index()
    is_time = metric.startswith("time_")
    d = d.sort_values(metric, ascending=not is_time)   # best method on the right
    fig, ax = plt.subplots(figsize=(1.2 * len(d) + 1, 4), facecolor=SURFACE)
    colors = [PALETTE[m] for m in d["model"]]
    x = np.arange(len(d))
    ax.bar(x, d[metric], width=0.55, color=colors, alpha=ALPHA, zorder=2)
    ax.errorbar(x, d[metric], yerr=d[f"std_{metric}"], fmt="none", ecolor=colors, elinewidth=4,
                capsize=0, zorder=3)
    ax.set_xticks(x, d["model"], rotation=30, ha="right")
    if is_time:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=d[metric].min() - 0.01)
    ax.set_ylabel(metric)
    _style_axes(ax)
    _save(fig, out, f"perf_{metric}")


def per_dataset_bars(agg: pd.DataFrame, metric: str, out: Path):
    """`metric` per task (x: task position in the suite) and method."""
    d = _named(agg)
    models = sorted(d["model"].unique())
    tasks = sorted(d["i_dataset"].unique())
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(8, len(tasks) // 2), 4), facecolor=SURFACE)
    for k, m in enumerate(models):
        s = d[d["model"] == m].set_index("i_dataset")[metric].reindex(tasks)
        ax.bar(np.arange(len(tasks)) + (k - (len(models) - 1) / 2) * w, s, width=w,
               color=PALETTE[m], alpha=ALPHA, label=m, zorder=2)
    ax.set_xticks(np.arange(len(tasks)), tasks)
    ax.set_xlabel("task (position in the suite)")
    ax.set_ylabel(metric)
    if not metric.startswith("time_"):
        ax.set_ylim(bottom=d[metric].min() - 0.01)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=min(len(models), 7),
              frameon=False, fontsize=8)
    _style_axes(ax)
    _save(fig, out, f"perf_datasets_{metric}")


def _pareto(x, y, maximize_y):
    """Points not dominated (lower x better; higher y better if maximize_y, else lower)."""
    x, y = np.asarray(x), np.asarray(y) * (-1 if maximize_y else 1)
    keep = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        keep[i] = not ((x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))).any()
    return keep


def _front_plot(data, x_col, y_col, maximize_y, ax, step):
    x, y = data[x_col].to_numpy(), data[y_col].to_numpy()
    front = data[_pareto(x, y, maximize_y)].sort_values(x_col)
    fx, fy = front[x_col].to_numpy(), front[y_col].to_numpy()
    if step:
        ax.step(np.append(fx, x.max() * 3), np.append(fy, fy[-1]), where="post",
                color="mediumseagreen", lw=3, alpha=ALPHA / 2, zorder=1)
    else:
        ax.plot(fx, fy, color="mediumseagreen", lw=3, alpha=ALPHA / 2, zorder=1)
    ax.scatter(fx, fy, s=140, facecolors="none", edgecolors="mediumseagreen", linewidths=2.5,
               alpha=ALPHA, zorder=2)
    texts = []
    for _, r in data.iterrows():
        c = PALETTE[r["model"]]
        ax.scatter(r[x_col], r[y_col], s=60, color=c, zorder=3)
        texts.append(ax.text(r[x_col] * 1.08, r[y_col], r["model"], fontsize=7, color=c,
                             va="center"))
    ax.set_xscale("log")
    ax.set_xlim(x.min() / 2, x.max() * 3)
    try:  # optional: move overlapping labels apart
        from adjustText import adjust_text
        adjust_text(texts, x=x, y=y, ax=ax, expand=(1.05, 1.3),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
    except ImportError:
        pass


TIME_LABELS = {
    "time_train_s_per_1K": "train time per 1K training data points (s)",
    "time_infer_s_per_1K": "inference time per 1K test data points (s)",
}


def pareto_front(agg: pd.DataFrame, perf: str, time_col: str, out: Path):
    """Mean `perf` vs. mean `time_col` over tasks, with the Pareto front."""
    d = _named(agg).groupby("model")[[perf, time_col]].mean().reset_index().dropna()
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=SURFACE)
    _front_plot(d, time_col, perf, True, ax, step=False)
    ax.set_xlabel(f"{TIME_LABELS.get(time_col, time_col)} (mean)")
    ax.set_ylabel(f"{perf} (mean)")
    _style_axes(ax)
    _save(fig, out, f"pareto_{time_col}_{perf}")


def improvability_vs_time(board: pd.DataFrame, time_col: str, out: Path):
    """Improvability vs. median runtime (as on the TabArena leaderboard), step Pareto front."""
    x_col = f"median_{time_col}"
    d = _named(board).dropna(subset=[x_col, "improvability"]).sort_values(x_col)
    fig, ax = plt.subplots(figsize=(7, 5.25), facecolor=SURFACE)
    _front_plot(d, x_col, "improvability", False, ax, step=True)
    ax.set_ylim(bottom=min(0, d["improvability"].min()) - 0.5)
    ax.set_xlabel(f"{TIME_LABELS.get(time_col, time_col)} (median)")
    ax.set_ylabel("improvability (%) [lower is better]")
    _style_axes(ax)
    _save(fig, out, f"pareto_improvability_vs_{time_col}")


# ---------------------------------------------------------------------------------------------- #
#  Runtime scaling
# ---------------------------------------------------------------------------------------------- #

B300_GB = 268          # usable device memory reported by torch on the paper's GPU
TIME_CAP_S = 7200      # a run above this ends a method's sweep
STOP_LABEL = {"oom": "OOM", "error": "error", "timeout": "time limit", "over_budget": "> 2 h"}
MEASURED = ("ok", "over_budget")   # over_budget rows hold valid timings (last size tried)


def _stop_reason(g):
    last = g.sort_values("n_train").iloc[-1]
    if last["status"] != "ok":
        return STOP_LABEL.get(last["status"], last["status"])
    return "> 30 min" if last["total_time"] > TIME_CAP_S else None


def _fmt_rows(v, _):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def _runtime_label(model):
    label, *_, group = STYLE[model]
    return label + SUBSAMPLE_NOTE.get(model, "") + (CPU_NOTE if group == "cpu" else "")


def runtime_scaling(files, out: Path, widths=(20, 200, 500)):
    """2 x len(widths) grid: fit + predict time and peak GPU memory against context rows."""
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["model"].isin(STYLE)]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, len(widths), figsize=(5 * len(widths), 8.6), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    placed = {(i, j): [] for i in range(2) for j in range(len(widths))}
    x_max = max(2.4e7, 1.5 * d.loc[d["status"].isin(MEASURED), "n_train"].max())
    if "host_offload" in d and d["host_offload"].eq(True).any():
        x_max *= 2.5          # room for the host-memory label right of the offloaded sizes
    for j, F in enumerate(widths):
        for i, metric in enumerate(["total_time", "peak_gpu_mem_gb"]):
            ax = axes[i, j]
            for model, (_, color, marker, ls, group) in STYLE.items():
                g = d[(d["model"] == model) & (d["n_features"] == F)].sort_values("n_train")
                ok = g[g["status"].isin(MEASURED)]
                if ok.empty or (metric == "peak_gpu_mem_gb" and group == "cpu"):
                    continue
                lw, z = (2.4, 5) if model == "FirePFN" else (1.6, 3)
                ax.plot(ok["n_train"], ok[metric], color=color, ls=ls, lw=lw, marker=marker,
                        ms=5.5, mec=SURFACE, mew=0.8, zorder=z, label=_runtime_label(model))
                why = _stop_reason(g)
                if why in ("OOM", "error") and group == "fm" and metric == "peak_gpu_mem_gb":
                    x, y = ok["n_train"].iloc[-1], ok[metric].iloc[-1]
                    dy = 3
                    for px, py in placed[(i, j)]:
                        if abs(np.log10(px) - np.log10(x)) < 0.35 and abs(py - (y + dy / 3)) < 12:
                            dy -= 11
                    placed[(i, j)].append((x, y + dy / 3))
                    ax.annotate(f"{why} ({STYLE[model][0].split(' (')[0]})", (x, y),
                                xytext=(5, dy), textcoords="offset points", fontsize=7, color=INK2,
                                zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE,
                                                    ec="none", alpha=0.85))
                if model == "FirePFN" and metric == "peak_gpu_mem_gb":
                    drop = ok[metric].values[1:] < 0.6 * ok[metric].values[:-1]
                    if drop.any():
                        k = int(np.argmax(drop)) + 1
                        ax.annotate("switches to\nlow-memory mode",
                                    (ok["n_train"].iloc[k], ok[metric].iloc[k]), xytext=(10, 105),
                                    textcoords="offset points", ha="left", fontsize=7, color=color,
                                    zorder=7, bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE,
                                                        ec="none", alpha=0.9),
                                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
                    if "host_offload" in ok and ok["host_offload"].eq(True).any():
                        # peak GPU memory excludes the context buffer once it is kept in host RAM
                        ax.annotate("context buffer\nin host RAM",
                                    (ok["n_train"].iloc[-1], ok[metric].iloc[-1]), xytext=(4, 28),
                                    textcoords="offset points", ha="left", fontsize=7, color=color,
                                    zorder=7, bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE,
                                                        ec="none", alpha=0.9),
                                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
            ax.set_xscale("log")
            if metric == "total_time":
                ax.set_yscale("log")
                ax.axhline(TIME_CAP_S, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
                ax.text(1.1e2, TIME_CAP_S * 1.12, "30 min", fontsize=7, color=INK2)
                ax.set_title(f"{F} features", fontsize=11, color=INK, loc="left")
                if j == 0:
                    ax.set_ylabel("fit + predict time (s), 1,000 test data points")
            else:
                ax.axhline(B300_GB, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
                ax.text(1.1e2, B300_GB - 14, "B300 memory (268 GB)", fontsize=7, color=INK2)
                ax.set_ylim(0, 290)
                if j == 0:
                    ax.set_ylabel("peak GPU memory (GB)")
                ax.set_xlabel("context (training) data points")
            ax.xaxis.set_major_locator(FixedLocator([10.0 ** k for k in range(2, 10) if 10.0 ** k <= x_max]))
            ax.xaxis.set_major_formatter(FuncFormatter(_fmt_rows))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(80, x_max)
            _style_axes(ax)
    handles, labels = [], []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    order = [_runtime_label(m) for m in STYLE if _runtime_label(m) in labels]
    hl = dict(zip(labels, handles))
    fig.legend([hl[lab] for lab in order], order, loc="upper center", ncol=6, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "Binary classification, 1 estimator, one NVIDIA B300; CPU models: no GPU "
             "memory. A line ends where the next size ran out of memory (OOM), failed, or exceeded "
             "the time budget (> 30 min or the per-run limit).", ha="center", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    _save(fig, out, "scaling_time_memory")

    ok = d[d["status"].isin(MEASURED)]
    ok.pivot_table(index=["n_features", "model"], columns="n_train", values="total_time",
                   aggfunc="first").to_csv(out / "scaling_table.csv", float_format="%.3f")
    summ = []
    for (F, model), g in d.groupby(["n_features", "model"]):
        gok = g[g["status"].isin(MEASURED)].sort_values("n_train")
        if gok.empty:
            continue
        summ.append(dict(features=F, method=_runtime_label(model),
                         max_rows=int(gok["n_train"].max()),
                         stop=_stop_reason(g) or f"reached {_fmt_rows(gok['n_train'].max(), 0)}",
                         time_1M_s=gok.set_index("n_train")["total_time"].get(1_000_000),
                         peak_mem_at_max_gb=round(float(gok["peak_gpu_mem_gb"].iloc[-1]), 1)))
    pd.DataFrame(summ).to_csv(out / "scaling_summary.csv", index=False, float_format="%.3f")
    print(f"Tables in {out}/")
