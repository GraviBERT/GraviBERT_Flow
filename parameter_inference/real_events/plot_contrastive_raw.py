"""Posteriors of the LIGO contrastive model on real strain, two inputs side by side:
raw + matched-filter alignment (stored samples) and raw without alignment (re-drawn
from the stored window), against the GWTC-2.1 reference.  Figures go to $REAL_EVENTS_DIR/raw_noalign/.

    python -m real_events.plot_contrastive_raw
"""
import json
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import corner

from real_events import _common as C
from real_events import fetch, gwtc

SLUG = "LIGO_transfer_contrastive_N24k_seed271"
EV_DIR = os.path.join(C.ANALYSIS_ROOT, "events")
NA_DIR = os.path.join(C.ANALYSIS_ROOT, "raw_noalign")
LABELS = ["m1 [Msun]", "m2 [Msun]", "chi_eff", "d [Mpc]"]
N = 5000


def main():
    torch.set_num_threads(2)
    with open(os.path.join(C.ANALYSIS_ROOT, "compare_rows.json")) as f:
        rows = json.load(f)
    windows = sorted({(r["event"], r["ifo"]) for r in rows if r["arm"] == "raw"})
    L = C.load_model(SLUG)
    data = {}
    for ev, ifo in windows:
        pe = gwtc.load_pe(fetch.pe_path(ev), max_samples=20000)
        ref = gwtc.reference_4d(pe, ifo)["ref4d_deq"]
        raw_al = np.load(os.path.join(EV_DIR, f"{ev}_{ifo}_raw_design.npz"))[f"samples/{SLUG}"]
        win = np.load(os.path.join(NA_DIR, f"window_{ev}_{ifo}_hp10_x1e21.npy"))
        raw_na, _, _ = C.draw_posterior(L, win, N)
        data[(ev, ifo)] = {"ref": ref, "raw_aligned": raw_al, "raw_noalign": raw_na}
        print(f"{ev} {ifo}: no-alignment median {np.median(raw_na, 0).round(2)}  (aligned {np.median(raw_al, 0).round(2)})")
    np.savez_compressed(os.path.join(NA_DIR, "contrastive_raw_noalign_samples.npz"),
                        **{f"{ev}_{ifo}": d["raw_noalign"] for (ev, ifo), d in data.items()})

    # ---- 1D marginals, 8 windows x 4 parameters
    fig, axes = plt.subplots(len(windows), 4, figsize=(17, 2.4 * len(windows)))
    for r_, (ev, ifo) in enumerate(windows):
        d = data[(ev, ifo)]
        for p in range(4):
            ax = axes[r_, p]
            ref = d["ref"][:, p]
            allv = np.concatenate([ref, d["raw_aligned"][:, p], d["raw_noalign"][:, p]])
            lo, hi = np.percentile(allv, [0.5, 99.5])
            bins = np.linspace(lo, hi, 80)
            ax.hist(ref, bins=bins, density=True, color="0.6", alpha=0.6, label="GWTC-2.1 (d = d_eq)")
            ax.hist(d["raw_aligned"][:, p], bins=bins, density=True, histtype="step", color="C0", lw=1.4, label="raw + matched-filter alignment")
            ax.hist(d["raw_noalign"][:, p], bins=bins, density=True, histtype="step", color="C1", lw=1.4, label="raw, no alignment (public 0.1 s time)")
            ax.set_yticks([])
            if r_ == len(windows) - 1:
                ax.set_xlabel(LABELS[p])
            if p == 0:
                ax.set_ylabel(f"{ev.split('_')[0]} {ifo}", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3, fontsize=9)
    fig.suptitle(f"{SLUG}: posteriors on raw LIGO strain ({N} samples each) vs GWTC-2.1", y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(NA_DIR, "posteriors_contrastive_marginals.png")
    fig.savefig(out, dpi=110); plt.close(fig); print(out)

    # ---- corner plots (d = d_eq convention) for two windows
    for ev, ifo in [("GW150914_095045", "H1"), ("GW190412_053044", "L1")]:
        d = data[(ev, ifo)]
        sub = np.random.default_rng(0).choice(len(d["ref"]), min(5000, len(d["ref"])), replace=False)
        kw = dict(labels=LABELS, plot_datapoints=False, plot_density=False, levels=(0.5, 0.9), hist_kwargs={"density": True}, smooth=1.0)
        fig = corner.corner(d["ref"][sub], color="black", **kw)
        corner.corner(d["raw_aligned"], fig=fig, color="C0", **kw)
        corner.corner(d["raw_noalign"], fig=fig, color="C1", **kw)
        fig.legend(handles=[mlines.Line2D([], [], color="black", label="GWTC-2.1 (d = d_eq)"),
                            mlines.Line2D([], [], color="C0", label="contrastive, raw + matched-filter alignment"),
                            mlines.Line2D([], [], color="C1", label="contrastive, raw, no alignment")],
                   loc="upper right", fontsize=9)
        fig.suptitle(f"{ev} {ifo}: raw strain, contrastive model", y=1.02)
        out = os.path.join(NA_DIR, f"corner_contrastive_raw_{ev}_{ifo}.png")
        fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig); print(out)


if __name__ == "__main__":
    main()
