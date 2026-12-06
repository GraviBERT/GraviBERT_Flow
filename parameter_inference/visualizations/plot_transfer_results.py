"""Transfer-learning result plots for the cross-PSD experiment (ET-B -> aLIGO).

Reads the same manifest that aggregate_results.py consumes, parses each run's
kind (transfer / scratch / zeroshot) and target-data size N from its name, and
renders the cross-PSD transfer figures.

Run names in the manifest must follow:  transfer_N1k, transfer_N5k,
transfer_N24k, scratch_N1k, scratch_N5k, scratch_N24k, zeroshot.

Figures written to parameter_inference/visualizations/transfer/:
  test_nll_vs_N.pdf       -- test NLL vs N; transfer + scratch lines, zero-shot ref line
  delta_nll_vs_N.pdf      -- DeltaNLL(N) = NLL_scratch - NLL_transfer (positive = transfer wins)
  eta_mae_vs_N.pdf        -- per-parameter MAE transfer ratio MAE_scratch / MAE_transfer
  crps_vs_N.pdf           -- per-parameter CRPS vs N
  coverage90_vs_N.pdf     -- per-parameter 90% CI coverage vs N
  nessai_jsd.pdf          -- per-parameter mean JSD vs nessai (best transfer vs best scratch)

Runs whose test_results.json is missing are skipped, so the script can be run
incrementally as cluster jobs land.

Usage:  python -m visualizations.plot_transfer_results --manifest reports/transfer_manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT_DIR = HERE / "transfer"

PARAMS = ["mass1", "mass2", "chi_eff", "distance"]
PARAM_LABEL = {
    "mass1": r"$m_1$", "mass2": r"$m_2$",
    "chi_eff": r"$\chi_{\rm eff}$", "distance": r"$d_L$",
}
N_FROM_TAG = {"N1k": 1000, "N5k": 5000, "N24k": 24000}


def resolve(path: str) -> Path:
    """Resolve a manifest path relative to the repo root if not absolute."""
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def load_json(path):
    if not path:
        return None
    fp = resolve(path)
    if not fp.exists():
        print(f"  missing: {fp}")
        return None
    with open(fp) as f:
        return json.load(f)


def parse_run(name: str):
    """(kind, N) from a run name. kind in {transfer, scratch, zeroshot}; N or None."""
    if "zeroshot" in name or "zero_shot" in name:
        return "zeroshot", None
    kind = "transfer" if "transfer" in name else ("scratch" if "scratch" in name else None)
    m = re.search(r"N\d+k", name)
    N = N_FROM_TAG.get(m.group(0)) if m else None
    return kind, N


def collect(manifest):
    """Return {kind: {N: test_results_dict}}, plus zeroshot dict and nessai map."""
    by_kind = {"transfer": {}, "scratch": {}}
    zeroshot = None
    nessai = {}  # kind -> summary_metrics list
    for run in manifest["runs"]:
        kind, N = parse_run(run["name"])
        tr = load_json(run.get("test_results"))
        if kind == "zeroshot":
            zeroshot = tr
            continue
        if kind is None or N is None:
            print(f"  skipping unparseable run name: {run['name']}")
            continue
        if tr is not None:
            by_kind[kind][N] = tr
        ness = load_json(run.get("nessai_summary"))
        if ness is not None:
            nessai[kind] = ness
    return by_kind, zeroshot, nessai


def _sorted_points(d: dict, key: str):
    """Return (Ns, values) sorted by N for a metric key, skipping missing."""
    Ns = sorted(n for n in d if key in d[n])
    return Ns, [d[n][key] for n in Ns]


def fig_test_nll(by_kind, zeroshot, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for kind, color in (("transfer", "C0"), ("scratch", "C1")):
        Ns, vals = _sorted_points(by_kind[kind], "test_nll")
        if Ns:
            ax.plot(Ns, vals, "o-", color=color, label=kind, lw=1.8)
    if zeroshot and "test_nll" in zeroshot:
        ax.axhline(zeroshot["test_nll"], color="C3", ls="--", lw=1.4,
                   label="zero-shot (no adaptation)")
    ax.set_xscale("log")
    ax.set_xlabel("LIGO training samples $N$")
    ax.set_ylabel("test NLL")
    ax.set_title("Cross-PSD transfer: test NLL vs target-data size")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.savefig(out / "test_nll_vs_N.pdf")
    fig.savefig(out / "test_nll_vs_N.png", dpi=150)
    plt.close(fig)
    print("  wrote test_nll_vs_N")


def fig_delta_nll(by_kind, out):
    common = sorted(set(by_kind["transfer"]) & set(by_kind["scratch"]))
    if not common:
        print("  skip delta_nll: no N with both transfer and scratch")
        return
    delta = [by_kind["scratch"][n]["test_nll"] - by_kind["transfer"][n]["test_nll"]
             for n in common]
    fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
    ax.bar([str(n) for n in common], delta, color="C2")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("LIGO training samples $N$")
    ax.set_ylabel(r"$\Delta$NLL = NLL$_{\rm scratch}-$NLL$_{\rm transfer}$")
    ax.set_title("Transfer benefit in nats (positive = transfer wins)")
    ax.grid(alpha=0.3, axis="y")
    fig.savefig(out / "delta_nll_vs_N.pdf")
    fig.savefig(out / "delta_nll_vs_N.png", dpi=150)
    plt.close(fig)
    print("  wrote delta_nll_vs_N")


def fig_eta_mae(by_kind, out):
    common = sorted(set(by_kind["transfer"]) & set(by_kind["scratch"]))
    if not common:
        print("  skip eta_mae: no N with both transfer and scratch")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for p in PARAMS:
        key = f"{p}_mae"
        eta = []
        for n in common:
            t = by_kind["transfer"][n].get(key)
            s = by_kind["scratch"][n].get(key)
            eta.append(s / t if (t and s and t > 0) else np.nan)
        ax.plot(common, eta, "o-", label=PARAM_LABEL[p], lw=1.6)
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("LIGO training samples $N$")
    ax.set_ylabel(r"$\eta_{\rm MAE} = $ MAE$_{\rm scratch}/$MAE$_{\rm transfer}$")
    ax.set_title(r"Per-parameter transfer ratio ($\eta>1$ = positive transfer)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.savefig(out / "eta_mae_vs_N.pdf")
    fig.savefig(out / "eta_mae_vs_N.png", dpi=150)
    plt.close(fig)
    print("  wrote eta_mae_vs_N")


def fig_per_param_vs_N(by_kind, zeroshot, metric_suffix, ylabel, title, fname, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, p in zip(axes.flat, PARAMS):
        key = f"{p}_{metric_suffix}"
        for kind, color in (("transfer", "C0"), ("scratch", "C1")):
            Ns, vals = _sorted_points(by_kind[kind], key)
            if Ns:
                ax.plot(Ns, vals, "o-", color=color, label=kind, lw=1.6)
        if zeroshot and key in zeroshot:
            ax.axhline(zeroshot[key], color="C3", ls="--", lw=1.2, label="zero-shot")
        ax.set_xscale("log")
        ax.set_xlabel("LIGO training samples $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(PARAM_LABEL[p])
        ax.grid(alpha=0.3, which="both")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out / f"{fname}.pdf")
    fig.savefig(out / f"{fname}.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {fname}")


def fig_nessai_jsd(nessai, out):
    if not nessai:
        print("  skip nessai_jsd: no nessai summaries in manifest")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    width = 0.35
    x = np.arange(len(PARAMS))
    for i, (kind, color) in enumerate((("transfer", "C0"), ("scratch", "C1"))):
        events = nessai.get(kind)
        if not events:
            continue
        means = []
        for p in PARAMS:
            vals = [ev["js_per_param"][p] for ev in events
                    if "js_per_param" in ev and p in ev["js_per_param"]]
            means.append(np.mean(vals) if vals else np.nan)
        ax.bar(x + (i - 0.5) * width, means, width, color=color, label=kind)
    ax.axhline(2e-3, color="red", ls="--", lw=0.9,
               label=r"LVK threshold ($2\times10^{-3}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([PARAM_LABEL[p] for p in PARAMS])
    ax.set_yscale("log")
    ax.set_ylabel("mean JSD vs nessai")
    ax.set_title("LIGO-domain nessai cross-check (best transfer vs best scratch)")
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend(frameon=False)
    fig.savefig(out / "nessai_jsd.pdf")
    fig.savefig(out / "nessai_jsd.png", dpi=150)
    plt.close(fig)
    print("  wrote nessai_jsd")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="reports/transfer_manifest.json",
                    help="Path to the transfer manifest (repo-relative or absolute)")
    args = ap.parse_args()

    manifest = load_json(args.manifest)
    if manifest is None:
        raise SystemExit(f"Manifest not found: {args.manifest}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_kind, zeroshot, nessai = collect(manifest)
    n_runs = sum(len(v) for v in by_kind.values()) + (1 if zeroshot else 0)
    print(f"Loaded {n_runs} runs with results. Writing figures to {OUT_DIR}")

    fig_test_nll(by_kind, zeroshot, OUT_DIR)
    fig_delta_nll(by_kind, OUT_DIR)
    fig_eta_mae(by_kind, OUT_DIR)
    fig_per_param_vs_N(by_kind, zeroshot, "crps", "CRPS",
                       "Per-parameter CRPS vs target-data size", "crps_vs_N", OUT_DIR)
    fig_per_param_vs_N(by_kind, zeroshot, "90_ci_coverage", "90% CI coverage",
                       "Per-parameter 90% coverage vs target-data size",
                       "coverage90_vs_N", OUT_DIR)
    fig_nessai_jsd(nessai, OUT_DIR)


if __name__ == "__main__":
    main()
