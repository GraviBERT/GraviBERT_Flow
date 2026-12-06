"""Raw GWOSC strain -> GraviBERTFlow, NO alignment, NO PSD, NO trigger, no change to the data.

The 4 s window is cut so that the public GWOSC event time (rounded to 0.1 s in
events.json) sits at the training merger index (PEAK_IDX = 14746). Two input
variants: 'hp10' = the training 10 Hz highpass only (part of the training input
format), 'none' = nothing at all. Every model draws its posterior; the GWTC
reference from compare_rows.json is shown for comparison only.

    python -m real_events.raw_noalign            (from parameter_inference/, ~1-2 min CPU)
"""
import json
import os
import time

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from real_events import _common as C
from real_events import condition, fetch

OUT = os.path.join(C.ANALYSIS_ROOT, "raw_noalign")
PARAMS = ["m1 [Msun]", "m2 [Msun]", "chi_eff", "d [Mpc]"]
VARIANTS = ["hp10", "none"]
N_SAMPLES = 5000


def reference_rows():
    with open(os.path.join(C.ANALYSIS_ROOT, "compare_rows.json")) as f:
        rows = json.load(f)
    ref = {}
    for r in rows:
        if r["arm"] != "raw":
            continue
        ref[(r["event"], r["ifo"], r["model"])] = {"med": r["ref_med"], "p05": r["ref_p05"], "p95": r["ref_p95"]}
    return ref


def main():
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)
    ref = reference_rows()
    events = sorted({k[0] for k in ref})
    loaders = {slug: C.load_model(slug) for slug in C.MODELS}
    short = {slug: slug.replace("LIGO_transfer_", "").replace("LIGO_", "").replace("IPhenom_300k_dataset_pretrained_EMA_log", "ET_Teacher")
             for slug in C.MODELS}
    results = []
    for ev in events:
        for ifo in ("H1", "L1"):
            s = fetch.load_strain(ev, ifo)
            t_coarse = fetch._event(ev)["gps_coarse"]
            seg, t_seg0 = condition.segment_around(s, t_coarse)
            wins = {"hp10": condition.crop_window(C.highpass_like_generator(seg, C.F_HP), t_seg0, t_coarse)[0],
                    "none": condition.crop_window(seg, t_seg0, t_coarse)[0]}
            rec = {"event": ev, "ifo": ifo, "gps_coarse": t_coarse, "peak_idx": C.PEAK_IDX if hasattr(C, "PEAK_IDX") else 14746,
                   "variants": {}}
            for var, win in wins.items():
                x = C.to_flow_input(win)
                v = {"rms_x1e21": float(x.std()), "max_abs_x1e21": float(np.abs(x).max()), "models": {}}
                for slug, L in loaders.items():
                    t0 = time.time()
                    smp, lp, _ = C.draw_posterior(L, x, N_SAMPLES)
                    v["models"][slug] = {"median": np.median(smp, 0).tolist(), "p05": np.percentile(smp, 5, 0).tolist(),
                                         "p95": np.percentile(smp, 95, 0).tolist(), "seconds": time.time() - t0}
                    r = ref.get((ev, ifo, slug))
                    if r:
                        v["models"][slug]["ref_median"] = r["med"]
                        v["models"][slug]["gwtc_median_inside_flow90"] = [bool(v["models"][slug]["p05"][j] <= r["med"][j] <= v["models"][slug]["p95"][j]) for j in range(4)]
                    m = v["models"][slug]["median"]
                    print(f"{ev} {ifo} {var:<4} rms {x.std():8.2f}  {short[slug]:<22} "
                          f"m1 {m[0]:6.1f} m2 {m[1]:6.1f} chi {m[2]:+.2f} d {m[3]:6.0f}"
                          + (f"   GWTC {r['med'][0]:.1f}/{r['med'][1]:.1f}/{r['med'][2]:+.2f}/{r['med'][3]:.0f}" if r else ""))
                rec["variants"][var] = v
                np.save(os.path.join(OUT, f"window_{ev}_{ifo}_{var}_x1e21.npy"), x)
            results.append(rec)

            # ---- figure: input windows (top) + posterior intervals per parameter (bottom)
            fig, axes = plt.subplots(2, 4, figsize=(17, 7))
            t = np.arange(len(x)) / C.FS
            for j, var in enumerate(VARIANTS):
                ax = axes[0, j]
                xw = C.to_flow_input(wins[var])
                ax.plot(t, xw, lw=0.4, color="0.3")
                ax.axvline(14746 / C.FS, color="C3", ls="--", lw=0.8)
                ax.set_title(f"{ev} {ifo} input '{var}' (x1e21, rms {xw.std():.1f})", fontsize=9)
                ax.set_xlabel("t [s]  (dashed = public GPS time -> training merger index)")
            for j in (2, 3):
                axes[0, j].axis("off")
            axes[0, 2].text(0, 0.9, "No trigger, no PSD, no bank, raw strain.\n"
                                    "Window cut so that the public GWOSC time (0.1 s precision)\n"
                                    "sits at the training merger index 14746.\n"
                                    "'hp10' = training 10 Hz highpass only; 'none' = nothing.\n"
                                    f"{N_SAMPLES} posterior samples per model; grey band = GWTC-2.1 90 % interval\n"
                                    "(d reference = d_eq mapped to the model's training PSD).",
                            fontsize=9, va="top", transform=axes[0, 2].transAxes)
            slugs = list(loaders)
            for p in range(4):
                ax = axes[1, p]
                for k, slug in enumerate(slugs):
                    r = ref.get((ev, ifo, slug))
                    if r:
                        ax.fill_betweenx([k - 0.45, k + 0.45], r["p05"][p], r["p95"][p], color="0.85", zorder=0)
                        ax.plot([r["med"][p]] * 2, [k - 0.45, k + 0.45], color="0.4", lw=1)
                    for vi, var in enumerate(VARIANTS):
                        m = rec["variants"][var]["models"][slug]
                        y = k + (-0.18 if vi == 0 else 0.18)
                        ax.errorbar(m["median"][p], y, xerr=[[m["median"][p] - m["p05"][p]], [m["p95"][p] - m["median"][p]]],
                                    fmt="o", ms=4, color=f"C{vi}", capsize=3, label=var if (p == 0 and k == 0) else None)
                ax.set_yticks(range(len(slugs))); ax.set_yticklabels([short[s] for s in slugs], fontsize=8)
                ax.set_xlabel(PARAMS[p]); ax.grid(axis="x", lw=0.3)
                if p == 3:
                    ax.set_xscale("log")
            axes[1, 0].legend(fontsize=8, title="input variant", loc="best")
            fig.suptitle(f"Raw strain, no alignment: {ev} {ifo}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"raw_noalign_{ev}_{ifo}.png"), dpi=120)
            plt.close(fig)

    with open(os.path.join(OUT, "raw_noalign.json"), "w") as f:
        json.dump({"n_samples": N_SAMPLES, "variants": VARIANTS, "results": results}, f, indent=1)

    # ---- markdown table
    lines = ["# Raw strain, no alignment (public GPS time at the training merger index)", "",
             "| event | ifo | input | rms x1e21 | model | m1 | m2 | chi_eff | d | GWTC m1/m2/chi/d | inside 90% (m1 m2 chi d) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rec in results:
        for var in VARIANTS:
            v = rec["variants"][var]
            for slug, m in v["models"].items():
                r = m.get("ref_median")
                ins = m.get("gwtc_median_inside_flow90")
                lines.append(f"| {rec['event']} | {rec['ifo']} | {var} | {v['rms_x1e21']:.1f} | {short[slug]} | "
                             f"{m['median'][0]:.1f} [{m['p05'][0]:.1f}, {m['p95'][0]:.1f}] | {m['median'][1]:.1f} [{m['p05'][1]:.1f}, {m['p95'][1]:.1f}] | "
                             f"{m['median'][2]:+.2f} [{m['p05'][2]:+.2f}, {m['p95'][2]:+.2f}] | {m['median'][3]:.0f} [{m['p05'][3]:.0f}, {m['p95'][3]:.0f}] | "
                             + (f"{r[0]:.1f} / {r[1]:.1f} / {r[2]:+.2f} / {r[3]:.0f} | " if r else "- | ")
                             + (" ".join("Y" if b else "n" for b in ins) if ins else "-") + " |")
    with open(os.path.join(OUT, "raw_noalign.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/raw_noalign.{{json,md}} + raw_noalign_<event>_<ifo>.png + window_*.npy")


if __name__ == "__main__":
    main()
