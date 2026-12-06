"""Same as plot_contrastive_raw (raw + alignment vs raw without alignment vs GWTC-2.1,
contrastive model) but WITHOUT the distance column.  Reads stored samples only.

    python -m real_events.plot_contrastive_raw_nodist
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from real_events import _common as C
from real_events import fetch, gwtc

SLUG = "LIGO_transfer_contrastive_N24k_seed271"
EV_DIR = os.path.join(C.ANALYSIS_ROOT, "events")
NA_DIR = os.path.join(C.ANALYSIS_ROOT, "raw_noalign")
LABELS = ["m1 [Msun]", "m2 [Msun]", "chi_eff"]


def main():
    with open(os.path.join(C.ANALYSIS_ROOT, "compare_rows.json")) as f:
        rows = json.load(f)
    windows = sorted({(r["event"], r["ifo"]) for r in rows if r["arm"] == "raw"})
    na = np.load(os.path.join(NA_DIR, "contrastive_raw_noalign_samples.npz"))
    fig, axes = plt.subplots(len(windows), 3, figsize=(13, 2.4 * len(windows)))
    for r_, (ev, ifo) in enumerate(windows):
        pe = gwtc.load_pe(fetch.pe_path(ev), max_samples=20000)
        ref = gwtc.reference_4d(pe, ifo)["ref4d_deq"]
        raw_al = np.load(os.path.join(EV_DIR, f"{ev}_{ifo}_raw_design.npz"))[f"samples/{SLUG}"]
        raw_na = na[f"{ev}_{ifo}"]
        for p in range(3):
            ax = axes[r_, p]
            allv = np.concatenate([ref[:, p], raw_al[:, p], raw_na[:, p]])
            lo, hi = np.percentile(allv, [0.5, 99.5])
            bins = np.linspace(lo, hi, 80)
            ax.hist(ref[:, p], bins=bins, density=True, color="0.6", alpha=0.6, label="GWTC-2.1")
            ax.hist(raw_al[:, p], bins=bins, density=True, histtype="step", color="C0", lw=1.4, label="raw + matched-filter alignment")
            ax.hist(raw_na[:, p], bins=bins, density=True, histtype="step", color="C1", lw=1.4, label="raw, no alignment (public 0.1 s time)")
            ax.set_yticks([])
            if r_ == len(windows) - 1:
                ax.set_xlabel(LABELS[p])
            if p == 0:
                ax.set_ylabel(f"{ev.split('_')[0]} {ifo}", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(NA_DIR, "posteriors_contrastive_marginals_nodist.png")
    fig.savefig(out, dpi=110); fig.savefig(out.replace(".png", ".pdf")); plt.close(fig); print(out)


if __name__ == "__main__":
    main()
