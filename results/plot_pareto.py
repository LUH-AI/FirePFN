"""TabArena-style Pareto fronts: improvability (%) vs. fit+predict time.

Protocol
- Data: <benchmark>/baselines.csv + <benchmark>/fire-pfn.csv, concatenated.
- Metric per task: binary -> 1 - ROC AUC; multiclass -> log loss
  (override per benchmark via MULTICLASS_METRIC, e.g. "accuracy").
- Missing runs (no row, or the metric is missing) are imputed per split with
  the default model (RandomForest): both error and time. Imputed methods are
  marked with * and the number of imputed datasets.
- Per dataset: error and time are averaged over all splits (repeat x fold).
- Improvability on a dataset = (err - err_best) / err, err_best = best method
  in the plot. Reported as the mean over datasets, in %.
- Time = training (fit) time per 1K samples, median over datasets
  (set TIME_COLS = ["fit_time", "pred_time"] for train + inference).

Outputs (figures/pareto/): pareto_<benchmark>.{pdf,png}, pareto_combined.{pdf,png},
pareto_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "figures" / "pareto"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- config ----
# Model id of our method in the CSVs.
OURS = "FIRE-PFN"
OURS_NAME = "FirePFN"
# Per-benchmark stand-in for OURS (shown as "(stand-in)"), if a run is missing.
OURS_OVERRIDE = {}
MULTICLASS_METRIC = {}  # default: log_loss
# Result files per benchmark folder (<HERE>/<benchmark>/<file>), concatenated.
RESULT_FILES = ["baselines.csv", "fire-pfn.csv"]
DEFAULT_MODEL = "RandomForest"
TIME_COLS = ["fit_time"]  # train time only
TIME_LABEL = "Median train time per 1K samples (s)"
SHOW_OPTIMUM = False  # TabArena-style "Optimum" arrow
BASELINES = ["CatBoost", "XGBoost", "RandomForest", "LightPFN1_5", "LightPFN",
             "TabDPT1_3", "TabICLv1", "TabICLv2", "TabPFNv2_5", "TabPFN3_5_Fast",
             "TabSwift", "Inpriora", "KumoTabularSmall", "SeldonMini"]
# Newer version replaces the older one wherever it was run.
SUPERSEDES = {"LightPFN1_5": "LightPFN"}

DISPLAY = {"LightPFN1_5": "LightPFN", "LightPFN": "LightPFN (v1)",
           "TabDPT1_3": "TabDPT 1.3", "TabICLv1": "TabICL v1", "TabICLv2": "TabICL v2",
           "TabPFNv2_5": "TabPFN v2.5", "TabPFN3_5_Fast": "TabPFN 3.5 (fast)",
           "KumoTabularSmall": "Kumo Tabular (S)", "SeldonMini": "Seldon Mini",
           "RandomForest": "Random Forest"}
TREES = {"CatBoost", "XGBoost", "RandomForest"}

INK, MUTED, GRID = "#1f1f1e", "#8a8983", "#e6e5e0"
# Marker shape encodes the model group, colour the individual model.
GROUPS = {  # key: (legend name, legend colour, marker, size)
    "ours":       (OURS_NAME,           "#D62728", "*", 420),
    "foundation": ("Foundation models", MUTED,     "o", 115),
    "trees":      ("Tree-based models", MUTED,     "s", 100),
}
# One colour per model, shared by all figures: Okabe-Ito colour-blind-safe
# palette (Wong, Nature Methods 8:441, 2011). Foundation models take the
# chromatic colours, trees black/grays (they are also told apart by the
# square marker). Older versions keep their successor's colour, hollow marker.
MODEL_COLORS = {
    "OURS":         "#D62728",  # red (highlight, outside Okabe-Ito; star marker)
    "TabICLv2":     "#0072B2",  # blue
    "TabICLv1":     "#0072B2",  # (hollow)
    "TabPFN3_5_Fast": "#56B4E9",  # sky blue
    "TabPFNv2_5":   "#56B4E9",  # (hollow)
    "TabDPT1_3":    "#009E73",  # bluish green
    "TabSwift":     "#CC79A7",  # reddish purple
    "Inpriora":     "#CC79A7",  # reddish purple (not run together with TabSwift)
    "KumoTabularSmall": "#F0E442",  # yellow
    "SeldonMini":   "#D55E00",  # vermillion
    "LightPFN1_5":  "#E69F00",  # orange
    "LightPFN":     "#E69F00",  # (hollow in the Pareto plots, where it means v1)
    "CatBoost":     "#000000",  # black
    "XGBoost":      "#666666",  # dark gray
    "RandomForest": "#AAAAAA",  # light gray
}
HOLLOW = {"TabICLv1", "LightPFN", "TabPFNv2_5"}


def model_color(m):
    return MODEL_COLORS.get(m, MODEL_COLORS["OURS"] if m == OURS else MUTED)

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType (camera-ready)
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",  # Times-like, matches LaTeX papers
    "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
})


PNG_DPI = 300


def save_fig(fig, path):
    """Save a figure as PDF (vector, for the paper) and PNG (preview) next to each other.
    The suffix of `path` is ignored."""
    path = Path(path)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": PNG_DPI})):
        fig.savefig(path.with_suffix(ext), bbox_inches="tight", **kw)


# ------------------------------------------------------------- evaluation ---
def load_results(benchmark):
    """All runs of one benchmark: the RESULT_FILES in HERE/<benchmark>/, concatenated."""
    folder = HERE / benchmark
    files = [folder / f for f in RESULT_FILES if (folder / f).exists()]
    if not files:
        raise FileNotFoundError(f"no result files {RESULT_FILES} in {folder}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def error_column(df, benchmark):
    mc_metric = MULTICLASS_METRIC.get(benchmark, "log_loss")
    err = np.where(df.task_type == "binary", 1 - df.roc_auc,
                   df.log_loss if mc_metric == "log_loss" else 1 - df.accuracy)
    return pd.Series(err, index=df.index)


def evaluate(df, benchmark):
    ours = OURS_OVERRIDE.get(benchmark, OURS)
    present = set(df.model)
    models = [m for m in [ours] + BASELINES if m in present]
    models = [m for m in models if not any(old == m and new in present
                                           for new, old in SUPERSEDES.items())]
    df = df[df.model.isin(models)].copy()
    df["err"] = error_column(df, benchmark)
    df["time"] = df[TIME_COLS].sum(axis=1, min_count=len(TIME_COLS))
    df.loc[df.err.isna(), "time"] = np.nan  # failed run -> impute both

    keys = ["task_id", "repeat", "fold"]
    grid = df[keys + ["n_samples"]].drop_duplicates(keys)  # all splits run
    idx = pd.MultiIndex.from_frame(grid[keys])
    wide_err = df.pivot_table(index=keys, columns="model", values="err").reindex(idx)
    wide_time = df.pivot_table(index=keys, columns="model", values="time").reindex(idx)

    imputed = {}
    for m in models:
        miss = wide_err[m].isna()
        imputed[m] = int(miss.groupby(level="task_id").any().sum())
        wide_err.loc[miss, m] = wide_err.loc[miss, DEFAULT_MODEL]
        wide_time.loc[miss, m] = wide_time.loc[miss, DEFAULT_MODEL]
    assert not wide_err.isna().any().any(), "default model missing on some split"

    err_ds = wide_err.groupby(level="task_id").mean()
    n_samples = grid.groupby("task_id").n_samples.first()
    time_ds = wide_time.groupby(level="task_id").mean().div(n_samples / 1000, axis=0)

    best = err_ds.min(axis=1)
    impr = err_ds.sub(best, axis=0).div(err_ds.where(err_ds > 0), axis=0).fillna(0)

    res = pd.DataFrame({
        "improvability_pct": impr.mean() * 100,
        "median_time_per_1k_s": time_ds.median(),
        "imputed_datasets": pd.Series(imputed),
    })
    res["n_datasets"] = len(err_ds)
    res["group"] = ["ours" if m == ours else "trees" if m in TREES else "foundation"
                    for m in res.index]
    res["stand_in"] = (res.group == "ours") & (res.index != OURS)
    res["name"] = [OURS_NAME if g == "ours" else DISPLAY.get(m, m)
                   for m, g in zip(res.index, res.group)]
    res = res.sort_values("improvability_pct")
    res.attrs["err_ds"] = err_ds  # per-dataset errors (used by plot_cd.py)
    return res


def pareto(res):
    pts = res.sort_values(["median_time_per_1k_s", "improvability_pct"])
    front, best = [], np.inf
    for m, r in pts.iterrows():
        if r.improvability_pct < best:
            front.append(m)
            best = r.improvability_pct
    return res.loc[front]


# --------------------------------------------------------- label placement --
def label(r):
    name = r["name"] + (" (stand-in)" if r.stand_in else "")
    if r.imputed_datasets:
        name += f"*({r.imputed_datasets})"
    return name


# (dx, dy) in points, ha, va; NEAR without, FAR with a thin leader line
NEAR = [(6, 2, "left", "bottom"), (6, -2, "left", "top"), (-6, 2, "right", "bottom"),
        (-6, -2, "right", "top"), (0, 7, "center", "bottom"), (0, -7, "center", "top"),
        (7, 0, "left", "center"), (-7, 0, "right", "center")]
FAR = [(18, 14, "left", "bottom"), (18, -14, "left", "top"), (-18, 14, "right", "bottom"),
       (-18, -14, "right", "top"), (0, 20, "center", "bottom"), (0, -20, "center", "top"),
       (28, 0, "left", "center"), (-28, 0, "right", "center")]
CANDIDATES = [c + (False,) for c in NEAR] + [c + (True,) for c in FAR]


def _box(px, py, w, h, dx, dy, ha, va):
    x = px + dx - {"left": 0, "center": w / 2, "right": w}[ha]
    y = py + dy - {"bottom": 0, "center": h / 2, "top": h}[va]
    return (x - 1.5, y - 1.5, x + w + 1.5, y + h + 1.5)


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _pdist(b, p):
    return np.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))


def place_labels(fig, ax, res, blocked):
    """Joint placement of all point labels (no external dependency).
    Each label picks one of CANDIDATES; the cost penalises overlaps with other
    labels / markers / the optimum arrow, leaving the axes, ambiguity (label
    nearer to a foreign marker than to its own) and leader lines. Greedy start,
    then coordinate descent until no single label can improve."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72  # points -> pixels
    pts = ax.transData.transform(res[["median_time_per_1k_s", "improvability_pct"]].values)
    axb = ax.get_window_extent(rend)
    is_ours = (res.group == "ours").values
    sizes = []
    for i, (_, r) in enumerate(res.iterrows()):
        t = ax.text(0, 0, label(r), fontweight="bold" if is_ours[i] else "normal",
                    fontsize=13 if is_ours[i] else 11)
        bb = t.get_window_extent(rend)
        sizes.append((bb.width, bb.height))
        t.remove()
    n = len(res)
    rad = [13 if o else 8 for o in is_ours]
    markers = [(x - rr, y - rr, x + rr, y + rr) for (x, y), rr in zip(pts, rad)]
    scale = [1.3 if o else 1.0 for o in is_ours]
    boxes = [[_box(pts[i][0], pts[i][1], *sizes[i], c[0] * k * scale[i], c[1] * k, c[2], c[3])
              for c in CANDIDATES] for i in range(n)]

    def own_cost(i, c):
        b = boxes[i][c]
        cost = 40.0 * CANDIDATES[c][4] + 2.0 * c  # prefer near + earlier slots
        cost += sum(_inter(b, m) for j, m in enumerate(markers) if j != i) * 3
        cost += sum(_inter(b, o) for o in blocked) * 3
        out = (max(0, axb.x0 - b[0]) + max(0, b[2] - axb.x1)
               + max(0, axb.y0 - b[1]) + max(0, b[3] - axb.y1))
        cost += out * 100
        if CANDIDATES[c][4]:  # a leader line must not cross foreign markers
            p0 = np.array(pts[i])
            p1 = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            for t in np.linspace(0.1, 0.9, 17):
                q = p0 + t * (p1 - p0)
                cost += 150 * sum(m[0] - 3 <= q[0] <= m[2] + 3 and m[1] - 3 <= q[1] <= m[3] + 3
                                  for j, m in enumerate(markers) if j != i)
        else:  # a near label must be unambiguous
            own = _pdist(b, pts[i])
            cost += 150 * sum(_pdist(b, pts[j]) < 1.6 * own + 6 for j in range(n) if j != i)
        return cost

    def pair_cost(i, ci, j, cj):
        return _inter(boxes[i][ci], boxes[j][cj]) * 5

    order = sorted(range(n), key=lambda i: not is_ours[i])
    choice = [0] * n
    for step, i in enumerate(order):  # greedy start
        choice[i] = min(range(len(CANDIDATES)), key=lambda c: own_cost(i, c) + sum(
            pair_cost(i, c, j, choice[j]) for j in order[:step]))
    for _ in range(30):  # coordinate descent
        changed = False
        for i in order:
            def total(c):
                return own_cost(i, c) + sum(pair_cost(i, c, j, choice[j])
                                            for j in range(n) if j != i)
            best = min(range(len(CANDIDATES)), key=total)
            if total(best) < total(choice[i]) - 1e-9:
                choice[i], changed = best, True
        if not changed:
            break

    for i, (_, r) in enumerate(res.iterrows()):
        dx, dy, ha, va, leader = CANDIDATES[choice[i]]
        ax.annotate(label(r), (r.median_time_per_1k_s, r.improvability_pct),
                    xytext=(dx * scale[i], dy), textcoords="offset points",
                    ha=ha, va=va, color=INK, zorder=5,
                    fontweight="bold" if is_ours[i] else "normal",
                    fontsize=13 if is_ours[i] else 11,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0,
                                    shrinkB=rad[i] / k + 1) if leader else None)


# --------------------------------------------------------------- plotting ---
def draw_optimum(fig, ax):
    """Short arrow towards the lower-left corner (fast + no improvability), as
    in the TabArena Pareto plots. Returns its display bbox."""
    tip, tail = (0.02, 0.03), (0.085, 0.115)
    ann = ax.annotate("Optimum", xy=tip, xytext=tail,
                      xycoords="axes fraction", textcoords="axes fraction",
                      ha="left", va="bottom", color=INK, fontsize=12, fontweight="bold",
                      arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5",
                                      color=INK, lw=1.3, shrinkA=1, shrinkB=0),
                      zorder=2)
    fig.canvas.draw()
    bb = ann.get_window_extent(fig.canvas.get_renderer())
    t = ax.transAxes.transform(tip)
    return (min(bb.x0, t[0]) - 3, min(bb.y0, t[1]) - 3, bb.x1 + 3, bb.y1 + 3)


BENCH_NAMES = {"tabarena": "TabArena", "talent": "TALENT",
               "beyondarena": "BeyondArena", "ramanbench": "RamanBench"}
COMBINED = ["talent", "beyondarena", "ramanbench"]  # supporting benchmarks, one figure


def draw_panel(ax, res):
    """Everything inside one axes except the point labels (those need the final layout)."""
    # Pareto front: vertical from the top at the fastest model, then steps.
    front = pareto(res).sort_values("median_time_per_1k_s")
    x, y = front.median_time_per_1k_s.values, front.improvability_pct.values
    ax.plot(np.r_[x[0], np.repeat(x, 2)[1:], 1e6], np.r_[1e6, np.repeat(y, 2)[:-1], y[-1]],
            color=MUTED, lw=1.0, ls="--", zorder=1)

    for m, r in res.iterrows():
        _, _, marker, size = GROUPS[r.group]
        c = model_color(m) if r.group != "ours" else MODEL_COLORS["OURS"]
        hollow = m in HOLLOW
        ax.scatter(r.median_time_per_1k_s, r.improvability_pct, s=size * (0.8 if hollow else 1),
                   marker=marker, facecolor="white" if hollow else c,
                   edgecolor=c if hollow else "white", linewidths=1.6 if hollow else 0.8,
                   zorder=4 if r.group == "ours" else 3)

    ax.set_xscale("log")
    xmin, xmax = res.median_time_per_1k_s.min(), res.median_time_per_1k_s.max()
    ax.set_xlim(xmin / 3, xmax * 4)
    # y-range fitted to the data (not forced to 0), lower bound on a multiple of 5
    ymin, ymax = res.improvability_pct.min(), res.improvability_pct.max()
    pad = 0.1 * (ymax - ymin)
    ax.set_ylim(max(0, np.floor((ymin - pad) / 5) * 5), ymax + pad)
    for sp in ax.spines.values():  # closed frame ("window")
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(0.8)
    ax.tick_params(colors=INK, labelcolor=INK, which="both", direction="out")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)


def plot(res, path, title=None):
    """Single benchmark figure (TabArena = headline figure, half page)."""
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    draw_panel(ax, res)
    ax.set_xlabel(TIME_LABEL, color=INK, fontweight="bold")
    ax.set_ylabel("Improvability (%)", color=INK, fontweight="bold")
    if title:
        ax.set_title(title, color=INK, fontweight="bold", fontsize=15, pad=8)
    fig.tight_layout()
    blocked = [draw_optimum(fig, ax)] if SHOW_OPTIMUM else []
    place_labels(fig, ax, res, blocked)
    save_fig(fig, path)
    plt.close(fig)


def plot_combined(results, path):
    """Supporting benchmarks side by side (spans both columns). Each panel has
    its own y-range; the x-label is shared."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.75 * len(results), 4.4))
    for ax, (bench, res) in zip(axes, results.items()):
        draw_panel(ax, res)
        ax.set_title(BENCH_NAMES.get(bench, bench), color=INK, fontweight="bold",
                     fontsize=15, pad=8)
    axes[0].set_ylabel("Improvability (%)", color=INK, fontweight="bold")
    mid = axes[len(axes) // 2]
    mid.set_xlabel(TIME_LABEL, color=INK, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    for ax, res in zip(axes, results.values()):
        blocked = [draw_optimum(fig, ax)] if SHOW_OPTIMUM else []
        place_labels(fig, ax, res, blocked)
    save_fig(fig, path)
    plt.close(fig)


def main():
    tables, combined = [], {}
    for bench in ["tabarena", "talent", "beyondarena", "ramanbench"]:
        df = load_results(bench)
        res = evaluate(df, bench)
        plot(res, OUT / f"pareto_{bench}.pdf", BENCH_NAMES.get(bench, bench))
        tables.append(res.assign(benchmark=bench, subset="all"))
        if bench in COMBINED:
            combined[bench] = res
        if bench == "beyondarena":
            for regime, sub in df.groupby("split_regime"):
                r = evaluate(sub, bench)
                plot(r, OUT / f"pareto_beyondarena_{regime}.pdf",
                     f"{BENCH_NAMES[bench]} ({regime} split)")
                tables.append(r.assign(benchmark=bench, subset=regime))
    plot_combined(combined, OUT / "pareto_combined.pdf")
    for t in tables:  # attrs hold DataFrames, which pd.concat cannot compare
        t.attrs = {}
    summary = pd.concat(tables).rename_axis("model").reset_index()
    summary.to_csv(OUT / "pareto_summary.csv", index=False)
    print(summary[["benchmark", "subset", "name", "improvability_pct",
                   "median_time_per_1k_s", "imputed_datasets"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
