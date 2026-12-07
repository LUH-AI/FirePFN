"""Critical-difference diagrams (Demsar, JMLR 2006) per benchmark.

Per-dataset errors are exactly those of the Pareto plots (plot_pareto.evaluate:
same metric, split averaging and Random-Forest imputation). On every dataset the
models are ranked by error (1 = best, ties averaged); the diagram shows the
average rank. Friedman test over all models; Nemenyi post-hoc test, critical
difference CD = q_alpha * sqrt(k (k + 1) / (6 N)). Models joined by a thick bar
are not significantly different (rank difference <= CD).

Output (figures/cd/): cd_<benchmark>.{pdf,png}, cd_all.{pdf,png}
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, studentized_range

try:  # python -m results.<script> (from the repo root)
    from .plot_pareto import (HERE, OURS_NAME, sc, INK, MUTED, GRID, BENCH_NAMES, MODEL_COLORS,
                             HOLLOW, evaluate, load_benchmark, model_color, save_fig, parse_cli)
except ImportError:  # python <script>.py
    from plot_pareto import (HERE, OURS_NAME, sc, INK, MUTED, GRID, BENCH_NAMES, MODEL_COLORS,
                            HOLLOW, evaluate, load_benchmark, model_color, save_fig, parse_cli)

OUT = HERE / "figures" / "cd"
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05
BENCHES = ["tabarena", "talent", "beyondarena", "ramanbench"]


def cd_stats(err_ds):
    ranks = err_ds.rank(axis=1, method="average")
    avg = ranks.mean().sort_values()
    n, k = err_ds.shape
    q = studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    p = friedmanchisquare(*[err_ds[c].values for c in err_ds.columns]).pvalue
    return avg, cd, p, n


def cliques(avg, cd):
    """Maximal groups of consecutive models whose rank range is <= CD."""
    r = avg.values
    out, last_end = [], -1
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] <= cd + 1e-12:
            j += 1
        if j > i and j > last_end:
            out.append((i, j))
            last_end = j
    return out


def draw_cd(ax, avg, cd, names, title=None):
    k = len(avg)
    lo, hi = 1, k
    half = (k + 1) // 2  # best half labelled on the left, rest on the right
    row_h = 1.0
    n_rows = max(half, k - half)
    bars = cliques(avg, cd)
    ax.set_xlim(lo - 0.9 - 0.35 * k / 4, hi + 0.9 + 0.35 * k / 4)
    y_axis = 0.0
    y_bar0 = 0.75
    y_label0 = y_bar0 + 0.55 * max(len(bars), 1) + 0.6
    ax.set_ylim(y_label0 + row_h * (n_rows - 0.4), -2.1)

    # rank axis
    ax.plot([lo, hi], [y_axis, y_axis], color=INK, lw=1.0)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y_axis, y_axis - 0.18], color=INK, lw=1.0)
        ax.text(t, y_axis - 0.3, str(t), ha="center", va="bottom", color=INK, fontsize=11)
    for t in np.arange(lo + 0.5, hi, 1):
        ax.plot([t, t], [y_axis, y_axis - 0.09], color=INK, lw=0.6)

    # CD bar (top left)
    ax.plot([lo, lo + cd], [-1.5, -1.5], color=INK, lw=1.2)
    for x in (lo, lo + cd):
        ax.plot([x, x], [-1.62, -1.38], color=INK, lw=1.2)
    ax.text(lo + cd / 2, -1.68, f"CD = {cd:.2f}", ha="center", va="bottom", color=INK,
            fontsize=11)
    if title:
        ax.text(hi + 0.9 + 0.35 * k / 4, -1.5, title, ha="right", va="center", color=INK,
                fontsize=14, fontweight="bold")

    # model labels with elbow lines
    x_left, x_right = ax.get_xlim()[0] + 0.05, ax.get_xlim()[1] - 0.05
    for i, (m, r) in enumerate(avg.items()):
        left = i < half
        row = i if left else k - 1 - i
        y = y_label0 + row * row_h
        xe = lo - 0.25 if left else hi + 0.25
        ours = names[m] == OURS_NAME or names[m].startswith(OURS_NAME)
        c = MODEL_COLORS["OURS"] if ours else model_color(m)
        ax.plot([r, r, xe], [y_axis, y, y], color=MUTED, lw=0.8, zorder=1)
        hollow = m in HOLLOW
        ax.plot(r, y_axis, marker="*" if ours else ("s" if c in ("#000000", "#666666", "#AAAAAA")
                                                     else "o"),
                ms=13 if ours else 7, color=c, markerfacecolor="white" if hollow else c,
                markeredgecolor=c if hollow else "white", markeredgewidth=1.4 if hollow else 0.6,
                zorder=6 if ours else 4, ls="")
        label = f"{names[m]}  ({r:.2f})" if left else f"({r:.2f})  {names[m]}"
        text, kw = sc(label, bold=ours, fontsize=12 if ours else 11)
        ax.text(xe - 0.08 if left else xe + 0.08, y, text, ha="right" if left else "left",
                va="center", color=INK, **kw)

    # cliques: thick bars just below the axis, staggered
    for b, (i, j) in enumerate(bars):
        y = y_bar0 + 0.55 * b
        ax.plot([avg.iloc[i] - 0.06, avg.iloc[j] + 0.06], [y, y], color=INK, lw=3.2,
                solid_capstyle="round", zorder=3)
    ax.axis("off")


def main():
    results = {}
    for bench in BENCHES:
        res = evaluate(load_benchmark(bench), bench)
        err = res.attrs["err_ds"]
        names = dict(zip(res.index, res.name + np.where(res.stand_in, " (stand-in)", "")))
        avg, cd, p, n = cd_stats(err)
        results[bench] = (avg, cd, names)
        print(f"\n{BENCH_NAMES[bench]}: N={n} datasets, k={len(avg)} models, "
              f"Friedman p={p:.1e}, CD={cd:.2f}")
        print("  " + ", ".join(f"{names[m]} {r:.2f}" for m, r in avg.items()))
        k = len(avg)
        fig, ax = plt.subplots(figsize=(7.0, 0.45 * ((k + 1) // 2) + 2.2))
        draw_cd(ax, avg, cd, names)
        save_fig(fig, OUT / f"cd_{bench}")
        plt.close(fig)

    heights = [0.45 * ((len(a) + 1) // 2) + 2.2 for a, _, _ in results.values()]
    fig, axes = plt.subplots(len(results), 1, figsize=(7.0, sum(heights)),
                             gridspec_kw=dict(height_ratios=heights, hspace=0.15))
    for ax, (bench, (avg, cd, names)) in zip(axes, results.items()):
        draw_cd(ax, avg, cd, names, title=BENCH_NAMES[bench])
    save_fig(fig, OUT / "cd_all")
    plt.close(fig)


if __name__ == "__main__":
    parse_cli(__doc__)
    main()
