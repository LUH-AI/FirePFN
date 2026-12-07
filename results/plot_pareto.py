"""TabArena-style Pareto fronts: improvability (%) vs. end-to-end (train + predict) time.

All numbers come from the release analysis (firepfn.eval.analysis), i.e. from
TabArena's own leaderboard code (bencheval), restricted to the models plotted:
- Data: <benchmark>/baselines.csv + <benchmark>/fire-pfn.csv, concatenated.
- Error per split: binary -> 1 - ROC AUC; multiclass -> log loss.
- A model without a valid ROC AUC / error on a split gets the reference model's
  (RandomForest's) scores there; such models are marked with * and the number of
  affected datasets.
- Improvability (bencheval): per dataset 1 - err_best / err (mean error over
  splits, err_best = best plotted model), mean over datasets, in %.
- Time: end-to-end (fit + predict) time, median over the datasets every plotted
  model ran itself (per dataset: mean over splits). Two views (TIME_MODES), one
  set of figures each: per 1K training rows (no suffix) and per dataset in
  seconds ("_per_dataset").

Outputs (figures/pareto/): pareto_<benchmark><suffix>.{pdf,png},
pareto_combined<suffix>.{pdf,png}, pareto_summary.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from firepfn.eval import analysis as A  # release analysis (TabArena's bencheval leaderboard)

HERE = Path(__file__).parent
OUT = HERE / "figures" / "pareto"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- config ----
# Model id of our method in the CSVs.
OURS = "FirePFN"
OURS_NAME = "FirePFN"
# Per-benchmark stand-in for OURS (shown as "(stand-in)"), if a run is missing.
OURS_OVERRIDE = {}
# Result files per benchmark folder (<HERE>/<benchmark>/<file>), concatenated.
RESULT_FILES = ["baselines.csv", "fire-pfn.csv"]
DEFAULT_MODEL = "RandomForest"  # reference model that fills missing splits
# Runtime views, one set of figures each: summary column, x-axis label, file suffix.
TIME_MODES = {
    "per_1k":      ("median_time_per_1k_s",
                    "Median end-to-end time per 1K training data points (s)", ""),
    "per_dataset": ("median_time_per_dataset_s",
                    "Median end-to-end time per dataset (s)", "_per_dataset"),
}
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
    # Only for text drawn with usetex=True (our label in small caps), Times-like.
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}",
})


PNG_DPI = 300
SAVE_PDF = True  # cleared by --no-pdf (parse_cli)


def parse_cli(doc):
    """Command line shared by the plot scripts: --no-pdf writes only the PNG previews."""
    global SAVE_PDF
    ap = argparse.ArgumentParser(description=(doc or "").split("\n")[0])
    ap.add_argument("--no-pdf", action="store_true", help="skip the PDFs, write only the PNGs")
    SAVE_PDF = not ap.parse_args().no_pdf


def save_fig(fig, path):
    """Save a figure as PDF (vector, for the paper; unless --no-pdf) and PNG (preview) next to
    each other. The suffix of `path` is ignored."""
    path = Path(path)
    exts = ((".pdf", {}),) if SAVE_PDF else ()
    for ext, kw in exts + ((".png", {"dpi": PNG_DPI}),):
        fig.savefig(path.with_suffix(ext), bbox_inches="tight", **kw)


# ------------------------------------------------------------- evaluation ---
def result_files(benchmark):
    folder = HERE / benchmark
    files = [folder / f for f in RESULT_FILES if (folder / f).exists()]
    if not files:
        raise FileNotFoundError(f"no result files {RESULT_FILES} in {folder}")
    return files


def load_results(benchmark):
    """Raw runs of one benchmark (fit_time / pred_time in s), RESULT_FILES concatenated."""
    return pd.concat([pd.read_csv(f) for f in result_files(benchmark)], ignore_index=True)


def load_benchmark(benchmark):
    """Runs of one benchmark as loaded by the release analysis (per-1K times of tabarena.ai)."""
    return A.load_results(result_files(benchmark))


def median_times(imp):
    """End-to-end (fit + predict) time per 1K training rows and per dataset (median over
    datasets of the mean over splits), from the per-1K times of the release analysis and on
    the same rows (NaN on imputed splits and outside the common datasets).
    Returns {summary column: per-model series}."""
    def rows(col):  # as in A.load_results: all rows of the task if n_train / n_test are missing
        ok = {"n_train", "n_test"} <= set(imp) and imp[["n_train", "n_test"]].notna().all().all()
        return imp[col] if ok else imp["n_samples"]
    n_train, n_test = rows("n_train"), rows("n_test")
    fit = imp["time_train_s_per_1K"] * n_train / 1000  # back to seconds per split
    pred = imp["time_infer_s_per_1K"] * n_test / 1000
    per_split = {
        "median_time_per_1k_s": (fit + pred) * 1000 / n_train,
        "median_time_per_dataset_s": fit + pred,
    }
    return {k: v.groupby([imp["task_id"], imp["model"]]).mean().groupby(level="model").median()
            for k, v in per_split.items()}


def evaluate(df, benchmark, verbose=False):
    """Leaderboard of the plotted models on `df` (from load_benchmark) via
    firepfn.eval.analysis / bencheval: one row per model."""
    ours = OURS_OVERRIDE.get(benchmark, OURS)
    present = set(df.model)
    models = [m for m in [ours] + BASELINES if m in present]
    models = [m for m in models if not any(old == m and new in present
                                           for new, old in SUPERSEDES.items())]
    df = A.add_error_column(df[df.model.isin(models)])
    imp, report = A.impute_missing_splits(df, DEFAULT_MODEL, A.METRIC, verbose=verbose)
    imp, common = A.restrict_runtime_to_common_tasks(imp, verbose=verbose)
    board = A.improvability_leaderboard(imp, DEFAULT_MODEL).set_index("model")
    report = report.set_index("model")

    res = pd.DataFrame({
        "improvability_pct": board["improvability"],
        **median_times(imp),
        "imputed_datasets": report["tasks_affected"],
        "imputed_splits": report["imputed_splits"],
        "elo": board["elo"],
        "mean_rank": board["mean_rank"],
        "winrate": board["winrate"],
    })
    res["n_datasets"] = imp.task_id.nunique()
    res["n_datasets_time"] = len(common)
    err_ds = imp.groupby(["task_id", "model"]).error.mean().unstack()
    res["group"] = ["ours" if m == ours else "trees" if m in TREES else "foundation"
                    for m in res.index]
    res["stand_in"] = (res.group == "ours") & (res.index != OURS)
    res["name"] = [OURS_NAME if g == "ours" else DISPLAY.get(m, m)
                   for m, g in zip(res.index, res.group)]
    res = res.sort_values("improvability_pct")
    res.attrs["err_ds"] = err_ds  # per-dataset errors (used by plot_cd.py)
    return res


def pareto(res):
    pts = res.sort_values(["time_s", "improvability_pct"])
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


def ours_tex(text, bold=False, italic=False):
    """`text` as LaTeX (for usetex=True) with our method's name in small caps."""
    t = text.replace("%", r"\%").replace("&", r"\&")
    t = t.replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$").replace("×", r"$\times$")
    t = t.replace(OURS_NAME, r"\textsc{%s}" % OURS_NAME).replace("  ", "~~")  # keep wide gaps
    if italic:
        t = r"\textit{%s}" % t
    return r"\textbf{%s}" % t if bold else t


def sc(text, bold=False, italic=False, **kw):
    """(text, kwargs) for ax.text / annotate / set_ylabel: through LaTeX with our name in
    small caps if the text contains it, else plain matplotlib text."""
    if OURS_NAME in text:
        return ours_tex(text, bold, italic), {**kw, "usetex": True}
    return text, {**kw, "fontweight": "bold" if bold else "normal",
                  "style": "italic" if italic else "normal"}


def sc_legend(leg):
    """Our method's name in small caps in a legend."""
    for t in leg.get_texts():
        if OURS_NAME in t.get_text():
            t.set_text(ours_tex(t.get_text()))
            t.set_usetex(True)
    return leg


def label_style(r, ours):
    """Label text and text kwargs; our method's name in bold small caps (LaTeX)."""
    return sc(label(r), bold=ours, fontsize=13 if ours else 11)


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
    pts = ax.transData.transform(res[["time_s", "improvability_pct"]].values)
    axb = ax.get_window_extent(rend)
    is_ours = (res.group == "ours").values
    sizes = []
    for i, (_, r) in enumerate(res.iterrows()):
        text, kw = label_style(r, is_ours[i])
        t = ax.text(0, 0, text, **kw)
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
        text, kw = label_style(r, is_ours[i])
        ax.annotate(text, (r.time_s, r.improvability_pct),
                    xytext=(dx * scale[i], dy), textcoords="offset points",
                    ha=ha, va=va, color=INK, zorder=5, **kw,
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
    front = pareto(res).sort_values("time_s")
    x, y = front.time_s.values, front.improvability_pct.values
    ax.plot(np.r_[x[0], np.repeat(x, 2)[1:], 1e6], np.r_[1e6, np.repeat(y, 2)[:-1], y[-1]],
            color=MUTED, lw=1.0, ls="--", zorder=1)

    for m, r in res.iterrows():
        _, _, marker, size = GROUPS[r.group]
        c = model_color(m) if r.group != "ours" else MODEL_COLORS["OURS"]
        hollow = m in HOLLOW
        ax.scatter(r.time_s, r.improvability_pct, s=size * (0.8 if hollow else 1),
                   marker=marker, facecolor="white" if hollow else c,
                   edgecolor=c if hollow else "white", linewidths=1.6 if hollow else 0.8,
                   zorder=4 if r.group == "ours" else 3)

    ax.set_xscale("log")
    xmin, xmax = res.time_s.min(), res.time_s.max()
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


def plot(res, path, title=None, xlabel=TIME_MODES["per_1k"][1]):
    """Single benchmark figure (TabArena = headline figure, half page)."""
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    draw_panel(ax, res)
    ax.set_xlabel(xlabel, color=INK, fontweight="bold")
    ax.set_ylabel("Improvability (%)", color=INK, fontweight="bold")
    if title:
        ax.set_title(title, color=INK, fontweight="bold", fontsize=15, pad=8)
    fig.tight_layout()
    blocked = [draw_optimum(fig, ax)] if SHOW_OPTIMUM else []
    place_labels(fig, ax, res, blocked)
    save_fig(fig, path)
    plt.close(fig)


def plot_combined(results, path, xlabel=TIME_MODES["per_1k"][1]):
    """Supporting benchmarks side by side (spans both columns). Each panel has
    its own y-range; the x-label is shared."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.75 * len(results), 4.4))
    for ax, (bench, res) in zip(axes, results.items()):
        draw_panel(ax, res)
        ax.set_title(BENCH_NAMES.get(bench, bench), color=INK, fontweight="bold",
                     fontsize=15, pad=8)
    axes[0].set_ylabel("Improvability (%)", color=INK, fontweight="bold")
    mid = axes[len(axes) // 2]
    mid.set_xlabel(xlabel, color=INK, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    for ax, res in zip(axes, results.values()):
        blocked = [draw_optimum(fig, ax)] if SHOW_OPTIMUM else []
        place_labels(fig, ax, res, blocked)
    save_fig(fig, path)
    plt.close(fig)


def main():
    tables, combined = [], {}
    for bench in ["tabarena", "talent", "beyondarena", "ramanbench"]:
        df = load_benchmark(bench)
        figs = [(evaluate(df, bench), f"pareto_{bench}", BENCH_NAMES.get(bench, bench), "all")]
        if bench == "beyondarena":
            figs += [(evaluate(sub, bench), f"pareto_beyondarena_{regime}",
                      f"{BENCH_NAMES[bench]} ({regime} split)", regime)
                     for regime, sub in df.groupby("split_regime")]
        for res, name, title, subset in figs:
            for col, xlabel, suffix in TIME_MODES.values():
                plot(res.assign(time_s=res[col]), OUT / f"{name}{suffix}.pdf", title, xlabel)
            tables.append(res.assign(benchmark=bench, subset=subset))
        if bench in COMBINED:
            combined[bench] = figs[0][0]
    for col, xlabel, suffix in TIME_MODES.values():
        plot_combined({b: r.assign(time_s=r[col]) for b, r in combined.items()},
                      OUT / f"pareto_combined{suffix}.pdf", xlabel)
    for t in tables:  # attrs hold DataFrames, which pd.concat cannot compare
        t.attrs = {}
    summary = pd.concat(tables).rename_axis("model").reset_index()
    summary.to_csv(OUT / "pareto_summary.csv", index=False)
    print(summary[["benchmark", "subset", "name", "improvability_pct",
                   *[c for c, _, _ in TIME_MODES.values()], "imputed_datasets"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parse_cli(__doc__)
    main()
