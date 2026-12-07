"""Scaling plot: fit + predict time vs. number of training samples (log-log).

Data: BeyondArena (widest size range: ~1e2 .. 1e6 training samples, one
hardware setup). One point per dataset and model (fit + predict time averaged
over splits) plus a smooth trend line per model (robust local-linear LOWESS
in log-log space). The per-1K plot marks the speedup of OURS over SPEEDUP_REF at
the largest size with a double arrow.

Output (figures/scaling/, each as .pdf and .png): scaling_time, scaling_time_per_1k,
scaling_time_per_test, scaling_speedup
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:  # python -m results.<script> (from the repo root)
    from .plot_pareto import HERE, OURS, OURS_NAME, sc, sc_legend, INK, MUTED, GRID, MODEL_COLORS, load_results, save_fig, parse_cli  # noqa: F401 (rcParams)
except ImportError:  # python <script>.py
    from plot_pareto import HERE, OURS, OURS_NAME, sc, sc_legend, INK, MUTED, GRID, MODEL_COLORS, load_results, save_fig, parse_cli  # noqa: F401 (rcParams)

OUT = HERE / "figures" / "scaling"
OUT.mkdir(parents=True, exist_ok=True)

BENCH = "beyondarena"
SIZE_COL = "n_train"
TIME_COLS = ["fit_time", "pred_time"]  # fit + predict (ICL models do most work at predict)
# model id: (display name, colour, marker, point size)
MODELS = {
    OURS:          (OURS_NAME,  MODEL_COLORS["OURS"], "*", 70),
    "TabICLv2":    ("TabICL v2", MODEL_COLORS["TabICLv2"], "o", 26),
}
SPEEDUP_REF = "TabICLv2"  # speedup of OURS relative to this model
BANDWIDTH = 0.4   # trend-line kernel width in decades of training samples
SMOOTH = 12       # extra Gaussian smoothing of the trend (grid points, of 200)
SLOPE_MIN_SIZE = 10_000  # fitted log-log slopes (optional legend entry) use datasets >= this size


def load():
    df = load_results(BENCH)
    df = df[df.model.isin(MODELS)].copy()
    df["time"] = df[TIME_COLS].sum(axis=1)
    per_ds = df.groupby(["model", "task_id"]).agg(size=(SIZE_COL, "mean"),
                                                  n_samples=("n_samples", "first"),
                                                  n_test=("n_test", "mean"),
                                                  time=("time", "mean")).reset_index()
    # same normalisation as the Pareto plots: per 1K samples of the dataset (train + test)
    per_ds["time_per_1k"] = per_ds["time"] / (per_ds["n_samples"] / 1000)
    per_ds["time_per_test_ms"] = per_ds["time"] / per_ds["n_test"] * 1000
    return per_ds


def trend(size, time, n=200, robust_iters=3):
    """Robust local-linear regression (LOWESS) of log10(time) on log10(size),
    evaluated within the data range. Local-linear fits carry the local slope
    up to the boundaries (a local mean/median flattens there, since it only
    sees data from one side); bisquare robustness weights damp single slow
    datasets. A final light smoothing pass pads by linear continuation."""
    lx, ly = np.log10(size.values), np.log10(time.values)
    grid = np.linspace(lx.min(), lx.max(), n)

    def local_linear(at, rw):
        w = np.exp(-0.5 * ((at[:, None] - lx[None, :]) / BANDWIDTH) ** 2) * rw[None, :]
        sw, sx, sy = w.sum(1), (w * lx).sum(1), (w * ly).sum(1)
        sxx, sxy = (w * lx * lx).sum(1), (w * lx * ly).sum(1)
        den = sw * sxx - sx ** 2
        slope = np.where(den > 1e-12, (sw * sxy - sx * sy) / np.where(den > 1e-12, den, 1), 0)
        icpt = (sy - slope * sx) / sw
        return icpt + slope * at

    rw = np.ones_like(lx)
    for _ in range(robust_iters):  # bisquare reweighting on the residuals
        res = ly - local_linear(lx, rw)
        s = np.median(np.abs(res)) or 1e-9
        u = np.clip(res / (6 * s), -1, 1)
        rw = (1 - u ** 2) ** 2
    fit = local_linear(grid, rw)

    h = 3 * SMOOTH
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / SMOOTH) ** 2)
    fit = np.convolve(np.pad(fit, h, mode="reflect", reflect_type="odd"), k / k.sum(),
                      mode="valid")
    return 10 ** grid, 10 ** fit


def main():
    per_ds = load()
    plot_time(per_ds, "time", "End-to-end time (s)", "scaling_time.pdf")
    plot_time(per_ds, "time_per_1k", "End-to-end time per 1K data points (s)",
              "scaling_time_per_1k.pdf", speedup_arrow=True)
    plot_time(per_ds, "time_per_test_ms", "End-to-end time per test example (ms)",
              "scaling_time_per_test.pdf", speedup_arrow=True)
    for col in ["time", "time_per_1k", "time_per_test_ms"]:  # numbers for the text: trend value at a few sizes
        rows = {}
        for m, (name, *_) in MODELS.items():
            g = per_ds[per_ds.model == m]
            x, y = trend(g["size"], g[col])
            rows[name] = pd.Series(np.interp(np.log10([1e3, 1e4, 2e4, 1e5, 1e6]), np.log10(x),
                                             y, left=np.nan, right=np.nan),
                                   index=["1k", "10k", "20k", "100k", "1M"])
        print(f"\n{col}:\n" + pd.DataFrame(rows).round(3).to_string())
    plot_speedup(per_ds)


def place_end_labels(fig, ax, label_at, lines, gap_pt=5):
    """Labels inside the frame, right-aligned at each line's end: the reference
    model (upper line) above it, ours (lower line) below it. The vertical position
    clears the line over the whole width of the text (matters for steep lines)."""
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72
    for m, (lx_end, ly_end) in label_at.items():
        name, ours, above = MODELS[m][0], m == OURS, m != OURS
        name, style = sc(name, bold=ours, color=INK, zorder=6, fontsize=13 if ours else 12,
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        probe = ax.text(0, 0, name, **style)
        w = probe.get_window_extent(rend).width
        probe.remove()
        xd, yd = ax.transData.transform(np.c_[lines[m]]).T
        x_end_d = ax.transData.transform((lx_end, ly_end))[0]
        span = (xd >= x_end_d - w) & (xd <= x_end_d)
        y_anchor = (yd[span].max() + gap_pt * k) if above else (yd[span].min() - 2.2 * gap_pt * k)
        _, y_data = ax.transData.inverted().transform((x_end_d, y_anchor))
        ax.annotate(name, (lx_end, y_data), ha="right", va="bottom" if above else "top",
                    **style)


def loglog_slope(g, col, min_size=SLOPE_MIN_SIZE):
    """OLS slope of log10(col) on log10(size) over datasets with size >= min_size."""
    h = g[g["size"] >= min_size]
    return np.polyfit(np.log10(h["size"]), np.log10(h[col]), 1)[0]


def draw_ref_lines(ax, start=(10 ** 2.2, 2.5), decades=1.0):
    """Faint guides for linear and quadratic scaling, fanning out from start
    over the given number of decades (placed in the empty upper-left corner)."""
    x0, y0 = start
    xs = np.logspace(np.log10(x0), np.log10(x0) + decades, 20)
    for power, lab in [(1, "linear"), (2, "quadratic")]:
        ys = y0 * (xs / x0) ** power
        ax.plot(xs, ys, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", color=MUTED, fontsize=11, style="italic")


def plot_time(per_ds, col, ylabel, filename, speedup_arrow=False,
              slopes=False, ref_lines=False, out=None):
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ends, label_at, lines = {}, {}, {}
    for m in list(MODELS)[::-1]:  # ours drawn last (on top)
        name, color, marker, size = MODELS[m]
        g = per_ds[per_ds.model == m]
        ours = m == OURS
        ax.scatter(g["size"], g[col], s=size, marker=marker, color=color,
                   alpha=0.55, edgecolor="white", linewidths=0.4, zorder=3 if ours else 2)
        x, y = trend(g["size"], g[col])
        ax.plot(x, y, color=color, lw=3.0 if ours else 2.2, zorder=5 if ours else 4)
        ends[m] = label_at[m] = (x[-1], y[-1])
        lines[m] = (x, y)

    if ref_lines:
        draw_ref_lines(ax)

    if speedup_arrow:  # <-> between the trend ends, with the speedup at the largest size
        (x_o, y_o), (x_r, y_r) = ends[OURS], ends[SPEEDUP_REF]
        xa = min(x_o, x_r)
        ax.annotate("", xy=(xa, y_r), xytext=(xa, y_o),
                    arrowprops=dict(arrowstyle="<->,head_width=0.3,head_length=0.5",
                                    color=INK, lw=1.3, shrinkA=6, shrinkB=6), zorder=6)
        ax.annotate(f"{y_r / y_o:.1f}× faster", (xa, np.sqrt(y_o * y_r)),
                    xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                    color=INK, fontsize=12, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        print(f"speedup arrow at {xa:.0f} samples: {y_r / y_o:.1f}x")

    ax.set_xscale("log")
    ax.set_yscale("log")
    lo, hi = per_ds["size"].min(), per_ds["size"].max()
    ax.set_xlim(lo / 1.6, hi * 1.6)
    ax.set_xlabel("Number of training data points", color=INK, fontweight="bold")
    ax.set_ylabel(ylabel, color=INK, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(0.8)
    ax.tick_params(colors=INK, labelcolor=INK, which="both", direction="out")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)

    def legend_name(m):
        n = MODELS[m][0]
        return f"{n} (slope {loglog_slope(per_ds[per_ds.model == m], col):.2f})" if slopes else n
    handles = [plt.Line2D([], [], color=c, marker=mk, ms=9 if mk == "*" else 7, lw=2.2,
                          markeredgecolor="white", markeredgewidth=0.4, label=legend_name(m))
               for m, (n, c, mk, _) in MODELS.items()]
    leg = sc_legend(ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                    ncol=len(handles), frameon=False, handletextpad=0.4, columnspacing=1.6,
                    borderaxespad=0))
    fig.tight_layout()
    fig.canvas.draw()
    place_end_labels(fig, ax, label_at, lines)
    save_fig(fig, (out or OUT) / filename)
    plt.close(fig)


def plot_speedup(per_ds):
    """Paired per-dataset speedup: time(reference) / time(ours), same datasets."""
    wide = per_ds.pivot_table(index="task_id", columns="model", values="time")
    size = per_ds.groupby("task_id")["size"].first()
    sp = (wide[SPEEDUP_REF] / wide[OURS]).dropna()
    size = size.loc[sp.index]
    ref_name = MODELS[SPEEDUP_REF][0]
    _, color, marker, psize = MODELS[OURS]

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.axhline(1, color=INK, lw=1.0, ls="--", zorder=1)
    ax.text(0.985, 1, "equal speed", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", color=MUTED, fontsize=11)
    ax.scatter(size, sp, s=psize, marker=marker, color=color, alpha=0.55,
               edgecolor="white", linewidths=0.4, zorder=3)
    x, y = trend(size, sp)
    ax.plot(x, y, color=color, lw=3.0, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    lo_y, hi_y = sp.min() / 1.4, sp.max() * 1.4
    ax.set_ylim(min(lo_y, 0.7), hi_y)
    ax.set_yticks([t for t in ticks if lo_y <= t <= hi_y or t == 1])
    ax.set_yticklabels([f"{t:g}×" for t in ax.get_yticks()])
    ax.minorticks_off()
    ax.set_xlim(size.min() / 1.6, size.max() * 1.6)
    ax.set_xlabel("Number of training data points", color=INK, fontweight="bold")
    text, kw = sc(f"Speedup of {OURS_NAME} over {ref_name}", bold=True, color=INK)
    ax.set_ylabel(text, **kw)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(INK)
        s.set_linewidth(0.8)
    ax.tick_params(colors=INK, labelcolor=INK, which="both", direction="out")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    fig.tight_layout()
    save_fig(fig, OUT / "scaling_speedup")
    plt.close(fig)

    xi, yi = trend(size, sp)
    at = np.interp(np.log10([1e3, 1e4, 1e5, 1e6]), np.log10(xi), yi, left=np.nan, right=np.nan)
    print(f"\nspeedup over {ref_name}: median {sp.median():.1f}x, geo-mean "
          f"{np.exp(np.log(sp).mean()):.1f}x, min {sp.min():.2f}x, max {sp.max():.1f}x, "
          f"slower on {(sp < 1).sum()}/{len(sp)} datasets")
    print("trend at 1k/10k/100k/1M:", np.round(at, 1))


if __name__ == "__main__":
    parse_cli(__doc__)
    main()
