"""Runtime and GPU memory of FirePFN vs. the baselines on synthetic data
(runtime/baselines.csv + runtime/fire-pfn.csv).

Setup: 1,000 test rows, binary; the number of training rows varies (100 .. 16M),
one figure per number of features (20, 200, 500). Values are means over repeats.
Runs with status "ok" or "over_budget" are plotted (OOM / timeout / error runs have
no timings). "over_budget" runs completed but exceeded the time budget (single
repeat), so larger sizes were not attempted; they are marked as a timeout at the
next size of the sweep.
- Speedup = time(baseline) / time(FirePFN), time = fit + predict (total_time):
  > 1 means FirePFN is faster.
- Runtime = absolute end-to-end time (total_time) of FirePFN and the foundation models, at
  every size that was run (FirePFN's large-scale runs beyond the baselines included).
  Vertical lines mark where FirePFN switches regime (first run with the flag set in
  runtime/fire-pfn.csv, see firepfn.eval.runtime): the streaming context path (streaming;
  without that column: contexts longer than stream_infer.stream_ctx_rows()), the encoder's
  recompute path when its full token buffer no longer fits on the GPU (token_recompute) and
  host-memory offloading of the context buffer (host_offload).
- GPU memory = peak GPU memory (peak_gpu_mem_gb), at every size that was run, with the same
  regime lines as the runtime plot. Tree models ran on CPU (0 GB) and are therefore not in
  that plot. With host offload, the context buffer in host memory is not included.
Models that subsample their context (column context_cap_rows: LightPFN 20K,
Seldon Mini 200K) are not shown beyond that size.
Failed runs (STOP_MARKERS) are marked at the size of the first failure, at the
height of the last successful point (dotted connector): cross = out of GPU memory,
diamond = timeout, triangle = error. An over-budget run (completed, but over the time
budget) gets the diamond on its own, last, marker.
Older model versions (plot_pareto.HOLLOW) are drawn with hollow markers.

Output (figures/scaling/, each as .pdf and .png): runtime_speedup_synthetic[_<f>feat],
runtime_synthetic[_<f>feat][_log], gpu_memory_synthetic[_<f>feat][_log]: runtime and GPU memory
from X_MIN (10K) rows on, on log-log axes, and with _log at every size on log-log
axes (no suffix for MAIN_FEATURES)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

try:  # python -m results.<script> (from the repo root)
    from .plot_pareto import HERE, OURS, OURS_NAME, sc, sc_legend, INK, MUTED, GRID, MODEL_COLORS, HOLLOW, save_fig, parse_cli  # noqa: F401 (rcParams)
except ImportError:  # python <script>.py
    from plot_pareto import HERE, OURS, OURS_NAME, sc, sc_legend, INK, MUTED, GRID, MODEL_COLORS, HOLLOW, save_fig, parse_cli  # noqa: F401 (rcParams)

# larger text than the shared plot_pareto style: these figures are shrunk to a column in the paper
plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "axes.titlesize": 17,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15})

OUT = HERE / "figures" / "scaling"
OUT.mkdir(parents=True, exist_ok=True)

OURS_RT = OURS  # FirePFN run in runtime/fire-pfn.csv
RUNTIME_DIR = HERE / "runtime"
RESULT_FILES = ["baselines.csv", "fire-pfn.csv"]
MAIN_FEATURES = 20  # headline setting (output without suffix)
VALID = ["ok", "over_budget"]  # statuses with usable timings
# Transparency (lines, markers) so crossing curves stay visible; FirePFN stays near-opaque.
ALPHA = {"line": 0.65, "marker": 0.65}
OURS_ALPHA = {"line": 0.95, "marker": 0.95}
_FAIL = dict(markeredgecolor=INK, markeredgewidth=0.7, ls="")
STOP_MARKERS = {  # run status: (legend label, marker style)
    "oom":         ("Out of memory",    dict(marker="X", ms=9, **_FAIL)),
    "timeout":     ("Timeout",          dict(marker="D", ms=6.5, **_FAIL)),
    "error":       ("Error",            dict(marker="v", ms=8, **_FAIL)),
}


# Shared per-model colours (Okabe-Ito, see plot_pareto.MODEL_COLORS); marker shape
# encodes the group as in the Pareto plots: circle = foundation model, square = tree.
MODELS = {  # model id: (display name, colour, marker)
    "TabPFN3_5_Fast":   ("TabPFN 3.5 (fast)", MODEL_COLORS["TabPFN3_5_Fast"], "o"),
    "TabPFNv2_5":       ("TabPFN v2.5",       MODEL_COLORS["TabPFNv2_5"],     "o"),
    "TabDPT1_3":        ("TabDPT 1.3",        MODEL_COLORS["TabDPT1_3"],      "o"),
    "TabICLv2":         ("TabICL v2",         MODEL_COLORS["TabICLv2"],       "o"),
    "LightPFN1_5":      ("LightPFN",          MODEL_COLORS["LightPFN1_5"],    "o"),
    "Inpriora":         ("Inpriora",          MODEL_COLORS["Inpriora"],       "o"),
    "KumoTabularSmall": ("Kumo Tabular (S)",  MODEL_COLORS["KumoTabularSmall"], "o"),
    "SeldonMini":       ("Seldon Mini",       MODEL_COLORS["SeldonMini"],     "o"),
    "CatBoost":         ("CatBoost",          MODEL_COLORS["CatBoost"],       "s"),
    "XGBoost":          ("XGBoost",           MODEL_COLORS["XGBoost"],        "s"),
}
OURS_STYLE = (OURS_NAME, MODEL_COLORS["OURS"], "*")
ALL_MODELS = {OURS_RT: OURS_STYLE, **MODELS}
FM_MODELS = {OURS_RT: OURS_STYLE,
             **{m: v for m, v in MODELS.items() if v[2] == "o"}}  # foundation models only
GPU_MODELS = FM_MODELS  # trees ran on CPU


def load_runs():
    return pd.concat([pd.read_csv(RUNTIME_DIR / f) for f in RESULT_FILES], ignore_index=True)


def load_caps(df):
    """Context cap per model ({model: rows}) from the context_cap_rows column."""
    if "context_cap_rows" not in df:
        return {}
    return df.groupby("model").context_cap_rows.max().dropna().to_dict()


def load_failures(df, n_features):
    """First run per model that ended the scaling sweep (status in STOP_MARKERS):
    {model: (n_train, status)}. A completed run over TIME_BUDGET counts as a timeout at its
    own size (it has a measurement, so the diamond sits on the last marker); over_budget runs
    within TIME_BUDGET (flagged under an earlier, shorter budget) are not failures."""
    df = df[df.n_features == n_features]
    over = df[(df.status == "over_budget") & (df.total_time > TIME_BUDGET)].copy()
    over["status"] = "timeout"
    fail = pd.concat([df[df.status.isin(list(STOP_MARKERS))], over])
    first = fail.sort_values("n_train").drop_duplicates("model")
    return {m: (n, st) for m, n, st in zip(first.model, first.n_train, first.status)}


def load(df, col, n_features):
    df = df[df.status.isin(VALID) & (df.n_features == n_features)]
    t = df.pivot_table(index="n_train", columns="model", values=col)
    t = t.reindex(columns=[OURS_RT] + list(MODELS))  # models without any run -> NaN
    # sizes where FirePFN and at least one baseline were run
    return t[t[OURS_RT].notna() & t[list(MODELS)].notna().any(axis=1)]


def load_all(df, col, n_features):
    """Like load(), but every size any model was run at (not only those shared with FirePFN)."""
    df = df[df.status.isin(VALID) & (df.n_features == n_features)]
    t = df.pivot_table(index="n_train", columns="model", values=col)
    return t.reindex(columns=list(ALL_MODELS))


def cap_context(table, caps):
    """Blank out sizes beyond a model's context cap (it subsamples there)."""
    table = table.copy()
    for m, cap in caps.items():
        if m in table:
            table.loc[table.index > cap, m] = np.nan
    return table


def draw_lines(ax, table, models, failed=None):
    for m, (name, color, marker) in list(models.items())[::-1]:  # first entry on top
        s = table[m].dropna()
        x, y = s.index.values.astype(float), s.values
        ours = m == OURS_RT
        alpha = OURS_ALPHA if ours else ALPHA
        kw = dict(color=color, lw=2.6 if ours else 2.0, zorder=5 if ours else 3,
                  alpha=alpha["line"], solid_capstyle="round")
        hollow = m in HOLLOW
        mk = dict(marker=marker, ms=11 if marker == "*" else 6,
                  markerfacecolor="white" if hollow else color,
                  markeredgecolor=color if hollow else "white",
                  markeredgewidth=1.3 if hollow else 0.6, ls="")
        if len(x) == 0:
            continue
        ax.plot(x, y, **kw)
        ax.plot(x, y, color=color, zorder=kw["zorder"] + 1, alpha=alpha["marker"], **mk)
        if failed and m in failed:
            n_fail, status = failed[m]
            style = dict(**STOP_MARKERS[status][1], color=color, zorder=kw["zorder"] + 2,
                         alpha=alpha["marker"])
            if n_fail > x.max():  # failed at that size
                ax.plot([x[-1], n_fail], [y[-1], y[-1]], color=color, lw=1.2, ls=":",
                        alpha=alpha["line"], zorder=kw["zorder"])
                ax.plot(n_fail, y[-1], **style)
            elif n_fail == x.max():  # over budget at the last measured size
                ax.plot(x[-1], y[-1], **style)


def _pow10_fmt(v, _=None):
    """Tick label for a log row axis: 10^k, or m x 10^k off the powers of ten."""
    k = int(np.floor(np.log10(v) + 1e-9))
    m = v / 10.0 ** k
    return f"$10^{{{k}}}$" if abs(m - 1) < 1e-9 else f"${m:g}{{\\times}}10^{{{k}}}$"


def _rows_fmt(v, _=None):
    """Tick label for a linear row axis: 0, 500K, 20M, 1.5M."""
    if v == 0:
        return "0"
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    return f"{v / 1e3:g}K"


def finish(fig, ax, table, models, ylabel, ticks, fmt, filename, failed=None, linear_y=False,
           rows_x=False, extra_xticks=(), title=None, ymin=None):
    """Axes, legend and saving. Log x; linear_y=True: linear y from 0 (ticks / fmt unused) and
    x ticks as row counts (100K, 1M, ...), else log y with the given ticks. extra_xticks: further
    x ticks besides the powers of ten (only those within the plotted range)."""
    lo, hi = table.index.min(), table.index.max()
    hi = max([hi] + [n for m, (n, _) in (failed or {}).items() if m in models])
    vals = table[list(models)].values
    if linear_y:
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.25, hi * 1.5)
        ax.set_xticks([t for t in [1e4, 1e5, 1e6, 1e7, 1e8, 1e9] if lo / 1.25 <= t <= hi * 1.5])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(_rows_fmt))
        ax.set_ylim(0, np.nanmax(vals) * 1.06)
        ax.yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo / 1.5, hi * 1.5)
        ylo, yhi = np.nanmin(vals) / 1.4, np.nanmax(vals) * 1.4
        if ymin is not None:  # room for a label below the data
            ylo = min(ylo, ymin)
        ax.set_ylim(ylo, yhi)
        ax.set_yticks([t for t in ticks if ylo <= t <= yhi])
        ax.set_yticklabels([fmt(t) for t in ax.get_yticks()])
        ax.set_xticks([t for t in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, *extra_xticks]
                       if lo / 1.5 <= t <= hi * 1.5])
        if rows_x:  # x ticks as row counts (10K, 1M, ...)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(_rows_fmt))
        else:  # 10^k, or m x 10^k for an extra tick
            ax.xaxis.set_major_formatter(plt.FuncFormatter(_pow10_fmt))
    ax.minorticks_off()
    if title:
        ax.set_title(title, color=INK, fontsize=17, fontweight="bold", pad=8)
    ax.set_xlabel("Number of training data points", color=INK, fontweight="bold")
    text, kw = sc(ylabel, bold=True, color=INK)
    ax.set_ylabel(text, **kw)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(INK)
        s.set_linewidth(0.8)
    ax.tick_params(colors=INK, labelcolor=INK, which="both", direction="out")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)

    handles = [plt.Line2D([], [], color=c, marker=mk, ms=10 if mk == "*" else 7, lw=2.0,
                          markerfacecolor="white" if m in HOLLOW else c,
                          markeredgecolor=c if m in HOLLOW else "white",
                          markeredgewidth=1.3 if m in HOLLOW else 0.6, label=n,
                          alpha=(OURS_ALPHA if m == OURS_RT else ALPHA)["marker"])
               for m, (n, c, mk) in models.items()]
    shown = {st for m, (_, st) in (failed or {}).items() if m in models}
    for st, (lab, style) in STOP_MARKERS.items():
        if st in shown:
            handles.append(plt.Line2D([], [], **style, color="white", label=lab,
                                      alpha=ALPHA["marker"]))
    leg = sc_legend(ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                              ncol=3, frameon=False,
                              handletextpad=0.4, columnspacing=0.9, handlelength=1.6,
                              borderaxespad=0))
    fig.tight_layout()
    # centre the legend under the axes *with* their y label and tick labels
    r = fig.canvas.get_renderer()
    leg.set_visible(False)
    bb = ax.get_tightbbox(r)
    leg.set_visible(True)
    cx = (bb.x0 + bb.x1) / 2 / fig.bbox.width
    y_lab = ax.xaxis.label.get_window_extent(r).y0 - 6 * fig.dpi / 72  # 6 pt below the x label
    cy = ax.transAxes.inverted().transform((0, y_lab))[1]
    leg.set_bbox_to_anchor((cx, cy), transform=blended_transform_factory(fig.transFigure,
                                                                           ax.transAxes))
    save_fig(fig, OUT / filename)
    plt.close(fig)


def plot_speedup(t, caps, suffix="", failed=None, title=None):
    sp = cap_context(t[list(MODELS)].div(t[OURS_RT], axis=0), caps)
    base = {m: v for m, v in FM_MODELS.items() if m != OURS_RT}  # no tree methods
    sp_fm = sp[list(base)].dropna(how="all")
    fig, ax = plt.subplots(figsize=(6.5, 5.8))  # axes about as wide as the legend
    ours_c = MODEL_COLORS["OURS"]
    ax.axhline(1, color=ours_c, lw=1.4, ls="--", zorder=2)
    text, kw = sc(f"{OURS_NAME} as fast", bold=True, color=ours_c, fontsize=15)
    ax.annotate(text, (0.015, 1), xycoords=ax.get_yaxis_transform(),
                xytext=(0, -5), textcoords="offset points", ha="left", va="top", **kw)
    note = dict(transform=ax.transAxes, ha="left", color=MUTED, fontsize=15)
    notes = [(0.015, 0.985, "top", "left", f"↑ {OURS_NAME} faster")]
    if np.nanmin(sp_fm.values) < 1:  # only if some baseline is faster (else no room below 1x)
        # bottom right: the "as fast" label sits bottom left
        notes.append((0.985, 0.015, "bottom", "right", f"↓ {OURS_NAME} slower"))
    for x, y, va, ha, s in notes:
        text, kw = sc(s, italic=True, va=va, **{**note, "ha": ha})
        ax.text(x, y, text, **kw)
    draw_lines(ax, sp_fm, base, failed)
    finish(fig, ax, sp_fm, base, f"Speedup of {OURS_NAME}",
           [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200], lambda v: f"{v:g}×",
           f"runtime_speedup_synthetic{suffix}", failed, title=title,
           ymin=0.5)  # room for the "as fast" label below 1x
    return sp


def regime_starts(df, n_features):
    """[(n_train, label)] where FirePFN changes its inference path in this sweep."""
    from firepfn.model.stream_infer import stream_ctx_rows
    ours = df[(df.model == OURS_RT) & (df.n_features == n_features) & df.status.isin(VALID)]
    out = []
    if "streaming" in ours:
        on = ours.loc[ours.streaming.eq(True), "n_train"]
        if len(on):
            out.append((stream_ctx_rows(), "streaming"))  # the threshold itself, not the next run
    else:
        thr = stream_ctx_rows()  # default of the runs (not overridden in the benchmark)
        if thr > 0 and (ours.n_train > thr).any():
            out.append((thr, "streaming"))
    for col, lab in [("token_recompute", "encoder recompute"), ("host_offload", "host offload")]:
        if col in ours:
            on = ours.loc[ours[col].eq(True), "n_train"]
            if len(on):
                out.append((on.min(), lab))
    return out


def draw_regimes(ax, regimes, side="left", top=False):
    """Dotted vertical line per regime start, label rotated on the given side of it, at the
    bottom (or top) of the axes."""
    c = MODEL_COLORS["OURS"]
    for x, lab in regimes:
        ax.axvline(x, color=c, lw=1.0, ls=(0, (1, 2)), alpha=0.8, zorder=2)
        ax.annotate(lab, (x, 0.98 if top else 0.02), xycoords=ax.get_xaxis_transform(),
                    rotation=90, xytext=(-2 if side == "left" else 2, 0),
                    textcoords="offset points", ha="right" if side == "left" else "left",
                    va="top" if top else "bottom", color=c,
                    fontsize=15, style="italic", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))


X_MIN = 10_000  # main runtime / GPU-memory figures start here (log-log)
TIME_BUDGET = 7200  # s (2 h), --max-seconds of the runtime sweeps (grey line)
RUNTIME_XTICKS = [450e6]  # largest FirePFN run (20 features); shown only where in range


def _plot_scaling(table, models, ylabel, ticks, fmt, name, failed, regimes, full_log,
                  budget=None, extra_xticks=(), title=None):
    """Main figure (full_log=False): sizes >= X_MIN, log-log, regime labels at the bottom.
    full_log=True: every size, log-log (file suffix _log)."""
    if not full_log:
        table = table[table.index >= X_MIN]
    fig, ax = plt.subplots(figsize=(7.1, 5.8))  # axes about as wide as the legend
    draw_regimes(ax, regimes, side="right" if not full_log else "left")
    if budget is not None:  # time budget: larger sizes were not attempted after exceeding it
        ax.axhline(budget, color="0.55", lw=1.2, ls="--", zorder=2)
        ax.annotate("timeout (2 h)", (0.02, budget), xycoords=("axes fraction", "data"),
                    xytext=(0, -3), textcoords="offset points", ha="left", va="top",
                    fontsize=15, style="italic", color="0.45", zorder=2)
    draw_lines(ax, table, models, failed)
    finish(fig, ax, table, models, ylabel, ticks, fmt, name + ("_log" if full_log else ""),
           failed, rows_x=not full_log, extra_xticks=extra_xticks, title=title)


def plot_runtime(t, caps, suffix="", failed=None, regimes=(), full_log=False, title=None):
    rt = cap_context(t, caps)
    _plot_scaling(rt, FM_MODELS, "End-to-end time (s)", [10.0 ** k for k in range(-3, 6)],
                  lambda v: f"$10^{{{int(round(np.log10(v)))}}}$", f"runtime_synthetic{suffix}",
                  failed, regimes, full_log, budget=TIME_BUDGET, extra_xticks=RUNTIME_XTICKS,
                  title=title)
    return rt[list(FM_MODELS)]


def plot_gpu(mem, suffix="", failed=None, regimes=(), full_log=False, title=None):
    _plot_scaling(mem, GPU_MODELS, "Peak GPU memory (GB)",
                  [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500], lambda v: f"{v:g}",
                  f"gpu_memory_synthetic{suffix}", failed, regimes, full_log, title=title)


def main():
    df = load_runs()
    caps = load_caps(df)
    for nf in sorted(df.n_features.unique()):
        suffix = "" if nf == MAIN_FEATURES else f"_{nf}feat"
        failed = load_failures(df, nf)
        n_test = df[df.n_features == nf].n_test.iloc[0]
        title = f"{nf} Features, End-to-End Runtime on {_rows_fmt(n_test)} Test Data Points"
        mem_title = f"{nf} Features, Peak GPU Memory on {_rows_fmt(n_test)} Test Data Points"
        sp = plot_speedup(load(df, "total_time", nf), caps, suffix, failed, title)
        print(f"\n=== {nf} features: speedup of {OURS_NAME} ({OURS_RT}) "
              f"= time(model) / time({OURS_NAME}):")
        print(sp.round(2).to_string())
        regimes = regime_starts(df, nf)
        rt = plot_runtime(load_all(df, "total_time", nf), caps, suffix, failed, regimes,
                          title=title)
        plot_runtime(load_all(df, "total_time", nf), caps, suffix, failed, regimes, full_log=True,
                     title=title)
        print(f"\n=== {nf} features: end-to-end time (s):")
        print(rt.round(3).to_string())
        mem = cap_context(load_all(df, "peak_gpu_mem_gb", nf), caps)[list(GPU_MODELS)]
        plot_gpu(mem, suffix, failed, regimes, title=mem_title)
        plot_gpu(mem, suffix, failed, regimes, full_log=True, title=mem_title)
        print(f"\n=== {nf} features: peak GPU memory (GB):")
        print(mem[list(GPU_MODELS)].round(2).to_string())


if __name__ == "__main__":
    parse_cli(__doc__)
    main()
