"""Plot functions for the paper figures.

Each function takes what paper_data returns, draws one figure and returns (fig, axes).
Appearance is set through keyword arguments:

  colors, labels, markers, linestyles   dicts keyed by series name; you pass only the entries
                                        you want to change, the rest keep their defaults
  linewidth, markersize, figsize, title, legend, legend_kw, grid
  axes                                  draw into existing axes instead of a new figure

Global look (fonts, spines, sizes) comes from set_theme(), which accepts the presets in
THEMES or any matplotlib style name (plt.style.available).
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

import paper_data as ld

# --------------------------------------------------------------------------- defaults
PALETTE = {
    "Scratch": "#D55E00", "Teacher": "#0072B2", "Contrastive": "#009E73",
    "Standard (same-data)": "#CC79A7", "Standard (SNR10)": "#E69F00", "Random init": "0.55",
}
PARAM_LABELS = {"mass1": r"$m_1$ [$M_\odot$]", "mass2": r"$m_2$ [$M_\odot$]",
                "chi_eff": r"$\chi_{\mathrm{eff}}$", "distance": r"$d_L$ [Mpc]"}
PARAM_SYMBOLS = {"mass1": r"$m_1$", "mass2": r"$m_2$", "chi_eff": r"$\chi_{\mathrm{eff}}$",
                 "distance": r"$d_L$"}

THEMES = {
    "paper": {"font.family": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"], "font.size": 10,
              "axes.titlesize": 11, "axes.linewidth": 1.0, "axes.spines.top": False,
              "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110},
    "serif": {"font.family": ["DejaVu Serif", "Times New Roman", "serif"], "mathtext.fontset": "dejavuserif",
              "font.size": 10, "axes.titlesize": 11, "axes.linewidth": 0.8, "axes.grid": True,
              "grid.linestyle": ":", "grid.alpha": 0.45, "legend.frameon": False, "figure.dpi": 110},
    "matplotlib": {},
}


def set_theme(name: str = "paper", font_size: float | None = None, font_family=None, **rc) -> None:
    """Reset matplotlib and apply a preset from THEMES or a matplotlib style name.
    font_size scales titles and tick labels with it; any rcParam can be passed as a keyword,
    e.g. set_theme("paper", axes_grid=True) (underscores stand for dots)."""
    mpl.rcdefaults()
    if name in THEMES:
        mpl.rcParams.update(THEMES[name])
    elif name in plt.style.available:
        plt.style.use(name)
    else:
        raise ValueError(f"unknown theme {name!r}; use one of {list(THEMES)} or plt.style.available")
    if font_size is not None:
        mpl.rcParams.update({"font.size": font_size, "axes.titlesize": font_size * 1.1,
                             "axes.labelsize": font_size, "legend.fontsize": font_size * 0.85,
                             "xtick.labelsize": font_size * 0.9, "ytick.labelsize": font_size * 0.9})
    if font_family is not None:
        mpl.rcParams["font.family"] = font_family
    by_underscore = {key.replace(".", "_"): key for key in mpl.rcParams}
    for k, v in rc.items():
        if k not in by_underscore:
            raise KeyError(f"{k!r} is not an rcParam (write it with underscores for dots, e.g. axes_grid)")
        mpl.rcParams[by_underscore[k]] = v


def save_figure(fig, name: str, outdir: str | os.PathLike = "figures", formats=("pdf", "png"), dpi: int = 200):
    """Write fig to <outdir>/<name>.<ext> for every format; returns the paths."""
    Path(outdir).mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = Path(outdir) / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(str(p))
    return paths


def _merge(defaults: dict, user: dict | None) -> dict:
    out = dict(defaults)
    out.update(user or {})
    return out


def _new_axes(axes, nrows, ncols, figsize, **kw):
    if axes is not None:
        axes = np.asarray(axes, dtype=object)
        if axes.size != nrows * ncols:
            raise ValueError(f"this figure needs {nrows} x {ncols} axes, got {axes.size}")
        axes = axes.reshape(nrows, ncols)
        return axes.flat[0].figure, axes
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
    return fig, axes


def _grid(ax, grid):
    if grid:
        ax.grid(True, ls=":", lw=0.6, alpha=0.5)


# =========================================================================== Fig. 1
def plot_scaling_summary(summary, *, panels=("test_nll", "gap", "chi_eff_deficit"),
                         colors=None, labels=None, markers=None, hollow=("Scratch",),
                         show_best_gap=True, linewidth=1.8, markersize=7, figsize=(13, 3.7),
                         titles=None, xticklabels=None, legend=True, legend_kw=None, grid=False, axes=None):
    """Fig. 1: test NLL, generalisation gap (final epoch solid, best checkpoint dashed) and the
    chi_eff boundary deficit against training-set size. summary = ld.scaling_summary(...)."""
    colors = _merge(PALETTE, colors)
    labels = _merge({}, labels)
    markers = _merge({"Scratch": "o", "Teacher": "s"}, markers)
    titles = _merge({"test_nll": "(a) test NLL", "gap": "(b) overfitting: late epoch vs best checkpoint",
                     "chi_eff_deficit": r"(c) $\chi_{\mathrm{eff}}$ boundary calibration"}, titles)
    ylabels = {"test_nll": "test NLL (nat)", "gap": "generalisation gap (nat)",
               "chi_eff_deficit": r"$\Delta^{(90)}_{\chi_{\mathrm{eff}}}$ (interior $-$ boundary)"}
    sizes = list(summary["size"].cat.categories) if hasattr(summary["size"], "cat") else list(dict.fromkeys(summary["size"]))
    x = np.arange(len(sizes))
    fig, axes = _new_axes(axes, 1, len(panels), figsize)
    for ax, panel in zip(axes.flat, panels):
        for arm, g in summary.groupby("arm", sort=False):
            g = g.set_index("size").reindex(sizes)
            c, mk = colors.get(arm), markers.get(arm, "o")
            style = dict(color=c, marker=mk, ms=markersize, lw=linewidth, mec=c,
                         mfc="white" if arm in hollow else c, mew=1.6)
            name = labels.get(arm, arm)
            if panel == "gap":
                after = sorted(set((g["final_epoch"] - g["best_epoch"]).dropna().astype(int)))
                when = (f"{after[0]} epochs after best" if len(after) == 1
                        else f"final epoch ({after[0]} to {after[-1]} after best)")
                ax.plot(x, g["gap_final"], ls="-", label=f"{name}, {when}", **style)
                if show_best_gap:
                    ax.plot(x, g["gap_best"], ls="--", alpha=0.65, label=f"{name}, best checkpoint",
                            **{**style, "ms": markersize * 0.8, "lw": linewidth * 0.7})
            else:
                ax.plot(x, g[panel], ls="-", label=name, **style)
        if panel == "test_nll":
            ax.axhline(0, color="0.5", lw=0.8)
        if panel == "chi_eff_deficit":
            ax.axhline(0, color="0.5", lw=0.6, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(xticklabels or sizes)
        ax.set_xlabel("training-set size $N$")
        ax.set_ylabel(ylabels[panel])
        ax.set_title(titles[panel])
        _grid(ax, grid)
        if legend:
            ax.legend(**_merge({"fontsize": 7.5 if panel == "gap" else 9}, legend_kw))
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. A2
def plot_scaling_curves(scaling, *, sizes=None, colors=None, labels=None, linewidth=1.9, alpha=0.85,
                        mark_crossing=True, ylim_above_best=2.0, figsize=(11.5, 8.4), ncols=2,
                        size_titles=None, legend=True, legend_kw=None, grid=False, axes=None):
    """Fig. A2: validation NLL per epoch, Scratch vs Teacher, one panel per training-set size.
    The circle marks the first epoch at which the Teacher reaches the best Scratch value
    (ld.convergence_speedup). scaling = ld.load_scaling()."""
    colors = _merge(PALETTE, colors)
    labels = _merge({}, labels)
    sizes = list(sizes or ld.SCALING_SIZES)
    size_titles = _merge({s: f"$N = {s}$" for s in sizes}, size_titles)
    speed = ld.convergence_speedup(scaling).set_index("size")
    nrows = int(np.ceil(len(sizes) / ncols))
    fig, axes = _new_axes(axes, nrows, ncols, figsize)
    for ax in axes.flat[len(sizes):]:
        ax.set_visible(False)
    for ax, size in zip(axes.flat, sizes):
        lo = np.inf
        for arm in ("Scratch", "Teacher"):
            c = scaling[(arm, size)]["curve"]
            ax.plot(c["epoch"], c["val_loss"], color=colors[arm], lw=linewidth, alpha=alpha, label=labels.get(arm, arm))
            lo = min(lo, c["val_loss"].min())
        best = speed.loc[size, "scratch_best_val_nll"]
        cross = speed.loc[size, "teacher_reaches_it_at_epoch"]
        ax.axhline(best, color=colors["Scratch"], ls=":", lw=0.9, alpha=0.6)
        if mark_crossing and cross is not None and not np.isnan(cross):
            ax.axvline(cross, color=colors["Teacher"], ls=":", lw=0.9, alpha=0.6)
            ax.plot([cross], [best], "o", ms=8, mfc="white", mec=colors["Teacher"], mew=1.8, zorder=5,
                    label=labels.get("crossing", "Teacher reaches Scratch best"))
        ax.set_ylim(lo - 0.3, best + ylim_above_best)
        ax.set_title(size_titles[size])
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation NLL")
        _grid(ax, grid)
        if legend:
            ax.legend(**_merge({"fontsize": 8}, legend_kw))
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. 2
def plot_detection_auc(det, *, backbones=("Teacher", "Contrastive", "Random init"), colors=None, labels=None,
                       markers=None, linewidth=1.9, markersize=6, show_frozen_probe=False, ylim=None,
                       figsize=(6.0, 4.4), title="Signal detection, full fine-tuning: AUC vs label budget",
                       xlabel="signal windows in the training set (plus as many noise-only windows)",
                       legend=True, legend_kw=None, grid=False, axes=None):
    """Fig. 2: test AUC of signal-vs-noise classification after full fine-tuning, against the
    label budget. show_frozen_probe adds the frozen linear probe AUC as a horizontal line
    (much lower, so the y-range widens). det = ld.load_detection()."""
    colors = _merge(PALETTE, colors)
    labels = _merge({}, labels)
    markers = _merge({"Teacher": "s", "Contrastive": "D", "Random init": "o"}, markers)
    fig, axes = _new_axes(axes, 1, 1, figsize)
    ax = axes.flat[0]
    ft = det[det["mode"] == "fine-tune"]
    for bb in backbones:
        g = ft[ft["backbone"] == bb].sort_values("label_budget")
        ax.plot(g["label_budget"], g["test_auc"], marker=markers.get(bb, "o"), color=colors[bb],
                lw=linewidth, ms=markersize, label=labels.get(bb, bb))
        if show_frozen_probe:
            pr = det[(det["mode"] == "frozen probe") & (det["backbone"] == bb)]
            if len(pr):
                ax.axhline(pr["test_auc"].iloc[0], color=colors[bb], ls="--", lw=1.0,
                           label=f"{labels.get(bb, bb)}, frozen probe ({pr['pooling'].iloc[0]})")
    budgets = np.sort(ft["label_budget"].unique())
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"$10^{{{int(round(np.log10(b)))}}}$" for b in budgets])
    ax.minorticks_off()
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test AUC")
    if title:
        ax.set_title(title)
    _grid(ax, grid)
    if legend:
        ax.legend(**_merge({"fontsize": 9, "loc": "lower right"}, legend_kw))
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. 3
def plot_glitch_classification(glitch, *, metric="test_auc", backbones=("Teacher", "Contrastive", "Random init"),
                               colors=None, labels=None, task_titles=None, bar_width=0.25, annotate=True,
                               value_fmt="{:.3f}", value_fontsize=6.5, ylim=(0.6, 1.03), figsize=(11, 4.2),
                               title="Glitch classification: frozen probe vs fine-tuning",
                               legend=True, legend_kw=None, grid=True, axes=None):
    """Fig. 3: AUC per task (glitch present at all / glitch vs simulated chirp), grouped by
    frozen probe and fine-tuning budget, one bar per backbone. glitch = ld.load_glitch_classification()."""
    colors = _merge(PALETTE, colors)
    labels = _merge({}, labels)
    task_titles = _merge({"glitch_present": "glitch present?", "glitch_vs_chirp": "glitch vs simulated chirp"},
                         task_titles)
    tasks = list(dict.fromkeys(glitch["task"]))
    budgets = sorted(glitch.loc[glitch["mode"] == "fine-tune", "label_budget"].unique())
    groups = [("frozen probe", None)] + [("fine-tune", b) for b in budgets]
    sel = glitch.loc[glitch["mode"] == "frozen probe", "pooling_selected_by"]
    how = sel.iloc[0] if len(sel) else None
    probe_label = "frozen probe" + (f"\n(pooling chosen on {how.split('_')[0]}. AUC)" if how in ("val_auc", "test_auc")
                                    else f"\n({how})" if how else "")
    group_labels = [probe_label if m == "frozen probe" else f"fine-tune\n{int(b) // 1000}k per class"
                    for m, b in groups]
    fig, axes = _new_axes(axes, 1, len(tasks), figsize, sharey=True)
    for ax, task in zip(axes.flat, tasks):
        sub = glitch[glitch["task"] == task]
        for k, bb in enumerate(backbones):
            vals = []
            for mode, b in groups:
                row = sub[(sub["backbone"] == bb) & (sub["mode"] == mode)]
                if b is not None:
                    row = row[row["label_budget"] == b]
                vals.append(row[metric].iloc[0] if len(row) else np.nan)
            xs = np.arange(len(groups)) + (k - (len(backbones) - 1) / 2) * bar_width
            ax.bar(xs, vals, bar_width, color=colors[bb], label=labels.get(bb, bb))
            if annotate:
                for xi, v in zip(xs, vals):
                    ax.text(xi, v + 0.004, value_fmt.format(v), ha="center", va="bottom",
                            fontsize=value_fontsize, rotation=90)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(group_labels, fontsize=8)
        ax.set_title(task_titles.get(task, task))
        ax.set_ylim(*ylim)
        if grid:
            ax.grid(True, axis="y", ls=":", alpha=0.5)
    axes.flat[0].set_ylabel(metric.replace("_", " ").replace("auc", "AUC"))
    if title:
        fig.suptitle(title, y=0.995)
    if legend:
        fig.legend(*axes.flat[0].get_legend_handles_labels(),
                   **_merge({"loc": "upper center", "ncol": len(backbones), "fontsize": 9, "frameon": False,
                             "bbox_to_anchor": (0.5, 0.945)}, legend_kw))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, axes


# =========================================================================== Fig. 4
DEFAULT_ZOOMS = ((-1.0, 0.0625, "last ~1 s"), (-0.25, 0.039, "last 0.25 s"), (-0.030, 0.020, "merger zoom"))


def plot_denoising(den, *, events=None, target_snrs=(8, 15, 30), methods=None, zooms=DEFAULT_ZOOMS,
                   highpass_recon_hz=10.0, colors=None, linewidths=None, alphas=None, labels=None,
                   noisy_color="0.87", clean_color="k", figsize=(16, 10.5),
                   title="Waveform denoising on test events (reconstructions shown above 10 Hz)",
                   legend=True, legend_kw=None, axes=None):
    """Fig. 4: noisy input, clean target and reconstructions for a few test events (rows) at
    three zoom levels around the merger (columns). Events are picked by SNR closest to
    target_snrs unless their indices are given. The merger is placed at the peak of |clean|.
    den = ld.load_denoising()."""
    methods = list(methods or den["recon"].keys())
    colors = _merge({"Contrastive, fine-tuned": "C3", "Teacher, frozen linear probe": "C2", "Wiener filter": "C0"}, colors)
    linewidths = _merge({m: 0.9 for m in methods} | {"Contrastive, fine-tuned": 1.1}, linewidths)
    alphas = _merge({m: 0.85 for m in methods} | {"Contrastive, fine-tuned": 1.0}, alphas)
    labels = _merge({"noisy": "noisy input", "clean": "clean signal"}, labels)
    idx = list(events) if events is not None else ld.pick_events_by_snr(den, target_snrs)
    fs = den["fs"]
    t = np.arange(den["x"].shape[1]) / fs
    sos = butter(4, highpass_recon_hz, btype="highpass", fs=fs, output="sos") if highpass_recon_hz else None
    fig, axes = _new_axes(axes, len(idx), len(zooms), figsize)
    for row, i in zip(axes, idx):
        x, y = den["x"][i], den["y"][i]
        peak = int(np.argmax(np.abs(y)))
        rec = {m: (sosfiltfilt(sos, den["recon"][m][i]) if sos is not None else den["recon"][m][i]) for m in methods}
        for ax, (lo, hi, name) in zip(row, zooms):
            sl = slice(max(peak + int(round(lo * fs)), 0), peak + int(round(hi * fs)))
            ax.plot(t[sl], x[sl], color=noisy_color, lw=0.6, label=labels["noisy"])
            ax.plot(t[sl], y[sl], color=clean_color, lw=1.5, label=labels["clean"])
            for m in methods:
                ax.plot(t[sl], rec[m][sl], color=colors.get(m), lw=linewidths[m], alpha=alphas[m], label=labels.get(m, m))
            ax.margins(x=0)
            ax.set_title(name, fontsize=9, color="0.4", loc="right")
        row[0].set_ylabel(f"SNR {den['snr'][i]:.1f}, $m_1$={den['m1'][i]:.0f}, $m_2$={den['m2'][i]:.0f} $M_\\odot$\n"
                          r"strain $\times\,10^{21}$")
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    if legend:
        fig.legend(*axes[0, 0].get_legend_handles_labels(),
                   **_merge({"loc": "upper center", "bbox_to_anchor": (0.5, 0.965), "ncol": 5, "fontsize": 9,
                             "frameon": False}, legend_kw))
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, axes


# =========================================================================== Fig. 5
def plot_transfer(ts, *, colors=None, labels=None, markers=None, linewidth=1.9, markersize=6,
                  show_seeds=True, seed_offset=1.07, annotate_delta=True, delta_frac=0.35, xtick_format="{:.0f}k",
                  xticklabels=None,
                  xlim=(700, 60000), figsize=(6.4, 4.4), xlabel="training-set size $N$ (Advanced LIGO events)",
                  ylabel="test NLL", legend=True, legend_kw=None, grid=False, axes=None):
    """Fig. 5: test NLL on the aLIGO test set vs training-set size, seed mean ± sample SD per
    arm, individual seeds as faint points, and the paired difference Δ = baseline − arm
    (mean ± SD over shared seeds) at each size, written delta_frac of the way up the gap.
    ts = ld.transfer_summary(ld.load_transfer())."""
    base, arm = ts["baseline"], ts["arm"]
    colors = _merge({"scratch": "#d62728", "transfer_EMA": "#1f77b4", "transfer_contrastive": PALETTE["Contrastive"]}, colors)
    labels = _merge({"scratch": "Scratch (Advanced LIGO)",
                     "transfer_EMA": r"Teacher, fine-tuned (ET-B $\to$ Advanced LIGO)",
                     "transfer_contrastive": r"Contrastive, fine-tuned (ET-B $\to$ Advanced LIGO)",
                     "seeds": "individual seeds"}, labels)
    markers = _merge({"scratch": "s", "transfer_EMA": "o", "transfer_contrastive": "D"}, markers)
    fig, axes = _new_axes(axes, 1, 1, figsize)
    ax = axes.flat[0]
    pa = ts["per_arm"]
    for a in (base, arm):
        g = pa[pa["arm"] == a].sort_values("train_size")
        if show_seeds:
            r = ts["runs"][ts["runs"]["arm"] == a]
            ax.scatter(r["train_size"] * seed_offset, r["test_nll"], s=18, color=colors[a], alpha=0.45,
                       linewidths=0, zorder=2, label=labels["seeds"] if a == base else None)
        ax.errorbar(g["train_size"], g["mean"], yerr=g["sd"], color=colors[a], lw=linewidth, marker=markers[a],
                    ms=markersize, capsize=3, capthick=1.0, zorder=3, label=labels[a])
    if annotate_delta:
        top = pa[pa["arm"] == base].set_index("train_size")["mean"]
        bot = pa[pa["arm"] == arm].set_index("train_size")["mean"]
        for _, d in ts["deltas"].iterrows():
            n = d["train_size"]
            ax.plot([n, n], [bot[n], top[n]], color="0.55", ls=":", lw=0.9, zorder=1)
            ax.annotate(f"$\\Delta = {d['mean']:.2f} \\pm {d['sd']:.2f}$", xy=(n, bot[n] + delta_frac * (top[n] - bot[n])),
                        xytext=(9, 0), textcoords="offset points", fontsize=8.5, va="center", color="0.25",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=6)
    sizes = np.sort(pa["train_size"].unique())
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels(xticklabels or [xtick_format.format(s / 1000) for s in sizes])
    ax.minorticks_off()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _grid(ax, grid)
    if legend:
        ax.legend(**_merge({"fontsize": 8.5, "loc": "upper right"}, legend_kw))
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. A1
def plot_pp(calib, *, models=None, params=ld.PARAMS, kind="central", n_levels=100, colors=None,
            labels=None, linewidth=1.9, fill=True, fill_alpha=0.18, annotate_ks=False,
            diagonal_kw=None, panel_size=(3.3, 3.0), row_titles=True, legend=True, axes=None):
    """Fig. A1: P-P calibration, one row per model and one column per parameter.

    kind="central": fraction of test events whose truth lies in the central credible interval
    of each level (the paper's curves). kind="rank": empirical CDF of the posterior ranks of
    the truth (the quantity the KS statistic is computed on). calib = ld.load_calibration()."""
    models = list(models or calib.keys())
    colors = _merge({"Scratch": PALETTE["Scratch"], "Teacher": PALETTE["Teacher"],
                     "Contrastive (frozen)": PALETTE["Contrastive"], "Standard (SNR10)": PALETTE["Standard (SNR10)"],
                     "Standard (same-data)": PALETTE["Standard (same-data)"]}, colors)
    labels = _merge({}, labels)
    diagonal_kw = _merge({"ls": "--", "lw": 1.0, "color": "0.35"}, diagonal_kw)
    levels = np.linspace(0, 1, n_levels)
    figsize = (panel_size[0] * len(params), panel_size[1] * len(models))
    fig, axes = _new_axes(axes, len(models), len(params), figsize)
    ks = ld.calibration_table({m: calib[m] for m in models}).set_index(["model", "param"])["KS"] if annotate_ks else None
    for row, model in zip(axes, models):
        r = calib[model]["ranks"][:, [ld.PARAMS.index(p) for p in params]]
        curve = ld.pp_coverage(r, levels) if kind == "central" else ld.rank_cdf(r, levels)
        c = colors.get(model, "k")
        for j, (ax, p) in enumerate(zip(row, params)):
            ax.plot(levels, curve[j], color=c, lw=linewidth, label="model")
            ax.plot([0, 1], [0, 1], label="ideal", **diagonal_kw)
            if fill:
                ax.fill_between(levels, curve[j], levels, color=c, alpha=fill_alpha)
            if ks is not None:
                ax.text(0.97, 0.05, f"KS {ks[(model, p)]:.3f}", transform=ax.transAxes, ha="right", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_title(PARAM_SYMBOLS[p] if not row_titles or j else f"{labels.get(model, model)}: {PARAM_SYMBOLS[p]}")
            ax.set_xlabel("credible level" if kind == "central" else "rank of the truth")
            if j == 0:
                ax.set_ylabel("empirical coverage" if kind == "central" else "cumulative fraction")
            if legend and j == len(params) - 1:
                ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. A3
def plot_nessai_corner(ns, *, params=ld.PARAMS, colors=None, labels=None, levels=(0.1, 0.5, 0.9),
                       linewidth=1.5, diag_linewidth=2.0, truth_kw=None, panel_size=2.6, title=None,
                       legend=True, legend_kw=None, axes=None):
    """Fig. A3: nessai vs GraviBERT Flow posteriors for one injection, KDE contours (lower
    triangle) and marginals (diagonal). levels are seaborn iso-proportion levels: 0.1 draws the
    contour that encloses 90 % of the mass. ns = ld.load_nessai(id)."""
    import seaborn as sns  # only this figure needs it

    colors = _merge({"nessai": "#0072B2", "flow": "#D55E00"}, colors)
    labels = _merge({"nessai": "nessai", "flow": "GraviBERT Flow"}, labels)
    truth_kw = _merge({"color": "red", "ls": "--", "lw": 1.2, "alpha": 0.8}, truth_kw)
    cols = [ld.PARAMS.index(p) for p in params]
    n = len(params)
    fig, axes = _new_axes(axes, n, n, (panel_size * n, panel_size * n))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            for src in ("nessai", "flow"):
                s = ns[src]
                if i == j:
                    sns.kdeplot(x=s[:, cols[j]], ax=ax, color=colors[src], lw=diag_linewidth, label=labels[src])
                else:
                    sns.kdeplot(x=s[:, cols[j]], y=s[:, cols[i]], ax=ax, color=colors[src], levels=list(levels),
                                linewidths=linewidth)
            ax.axvline(ns["truth"][cols[j]], **truth_kw)
            if i != j:
                ax.axhline(ns["truth"][cols[i]], **truth_kw)
            else:
                ax.set_yticks([])
            ax.set_xlabel(PARAM_LABELS[params[j]] if i == n - 1 else "")
            ax.set_ylabel(PARAM_LABELS[params[i]] if (j == 0 and i != j) else "")
            if i != n - 1:
                ax.set_xticklabels([])
            if j != 0 and i != j:
                ax.set_yticklabels([])
    if legend:
        fig.legend(*axes[0, 0].get_legend_handles_labels(),
                   **_merge({"loc": "upper right", "bbox_to_anchor": (0.95, 0.95), "fontsize": 11}, legend_kw))
    if title is None:
        title = (f"Injection {ns['id']}: SNR {ns['snr']:.1f}, $q$ = {ns['q']:.1f}, "
                 f"mean JSD {ns['js_mean']:.3f} nat")
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout()
    return fig, axes


# =========================================================================== Fig. A5
def plot_real_event_marginals(real, *, windows=(("GW150914", "H1"), ("GW150914", "L1"),
                                                 ("GW170814", "H1"), ("GW170814", "L1")),
                              model="Contrastive (aLIGO fine-tuned)", params=("mass1", "mass2", "chi_eff"),
                              show_gwtc=True, show_noalign=True, bins=60, colors=None, labels=None,
                              linewidth=1.4, panel_size=(4.3, 2.3), param_labels=None,
                              title=None, legend=True, legend_kw=None, axes=None):
    """Fig. A5: marginal posteriors on public GWOSC strain (raw-strain arm), one row per event
    and detector. Grey: GWTC-2.1 reference in the model's space. Blue: the window containing
    the event (matched-filter alignment). Orange: the same window placed at the public GWOSC
    event time (Contrastive only). The distance is in the model's convention (distance of a
    pure h+ signal with the detector's amplitude, d_eq); the GWTC samples are mapped into it.
    Masses are detector-frame for both. real = ld.load_real_events()."""
    param_labels = _merge({**PARAM_LABELS, "mass1": r"$m_1^{\mathrm{det}}$ [$M_\odot$]",
                           "mass2": r"$m_2^{\mathrm{det}}$ [$M_\odot$]", "distance": r"$d_{\mathrm{eq}}$ [Mpc]"},
                          param_labels)
    colors = _merge({"gwtc": "0.6", "event": "#0072B2", "noalign": "#E69F00"}, colors)
    noalign_ok = show_noalign and model.startswith("Contrastive")
    labels = _merge({"gwtc": "GWTC-2.1", "event": "window with the event, matched-filter alignment",
                     "noalign": "window with the event, public 0.1 s event time"}, labels)
    cols = [ld.PARAMS.index(p) for p in params]
    figsize = (panel_size[0] * len(params), panel_size[1] * len(windows))
    fig, axes = _new_axes(axes, len(windows), len(params), figsize)
    for row, key in zip(axes, windows):
        r = real[key]
        for ax, j in zip(row, cols):
            series = [r["models"][model][:, j]]
            if show_gwtc:
                series.append(r["gwtc"][:, j])
            if noalign_ok:
                series.append(r["noalign"][:, j])
            edges = np.linspace(*np.percentile(np.concatenate(series), [0.5, 99.5]), bins + 1)
            if show_gwtc:
                ax.hist(r["gwtc"][:, j], bins=edges, density=True, color=colors["gwtc"], alpha=0.6, label=labels["gwtc"])
            ax.hist(r["models"][model][:, j], bins=edges, density=True, histtype="step", color=colors["event"],
                    lw=linewidth * 1.3, label=labels["event"])
            if noalign_ok:
                ax.hist(r["noalign"][:, j], bins=edges, density=True, histtype="step", color=colors["noalign"],
                        lw=linewidth, label=labels["noalign"])
            ax.set_yticks([])
            if key == windows[-1]:
                ax.set_xlabel(param_labels[ld.PARAMS[j]])
        row[0].set_ylabel(f"{key[0]}\n{key[1]}")
    title = f"{model}, raw strain" if title is None else title
    h_in = fig.get_figheight()          # header (title + legend) gets a fixed height in inches
    if title:
        fig.suptitle(title, y=1 - 0.08 / h_in, fontsize=11)
    if legend:
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, **_merge({"loc": "upper center", "ncol": 3, "fontsize": 8.5, "frameon": False,
                                     "bbox_to_anchor": (0.5, 1 - 0.32 / h_in)}, legend_kw))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / h_in))
    return fig, axes
