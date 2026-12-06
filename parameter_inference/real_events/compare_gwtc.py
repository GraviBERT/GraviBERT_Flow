"""
Compare the flow posteriors on real events with the GWTC reference.

Reference (from the PE release, used ONLY for comparison, never for the model input):
  m1_det, m2_det, chi_eff, and two distance conventions
    d_L            luminosity distance
    d_eq           h+-equivalent distance for this detector (antenna + inclination): d_L*a/R
The JSD helpers are copied from evaluation/nessai_comparison.py (compute_js_divergence and
its histogram helpers), which cannot be imported without nessai installed.

    python -m real_events.compare_gwtc
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List

import numpy as np

from real_events import _common as C
from real_events import fetch, gwtc

PARAMS = ["mass1", "mass2", "chi_eff", "distance"]
LABELS = [r"$m_1^{\rm det}$ [M$_\odot$]", r"$m_2^{\rm det}$ [M$_\odot$]", r"$\chi_{\rm eff}$", r"$d$ [Mpc]"]
EV_DIR = os.path.join(C.ANALYSIS_ROOT, "events")


# --------------------------------------------------------------------------- JSD (copied from nessai_comparison.py)
def _hist1d_js(a: np.ndarray, b: np.ndarray, num_bins: int = 50) -> float:
    from scipy.spatial.distance import jensenshannon
    lo = float(min(a.min(), b.min())); hi = float(max(a.max(), b.max()))
    if hi <= lo:
        return 0.0
    pad = 1e-6 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, num_bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True); pb, _ = np.histogram(b, bins=edges, density=True)
    pa = pa / max(pa.sum(), 1e-30); pb = pb / max(pb.sum(), 1e-30)
    d = jensenshannon(pa, pb, base=np.e)
    return float(d ** 2) if np.isfinite(d) else float("nan")


def _hist2d_js(a: np.ndarray, b: np.ndarray, num_bins: int = 50) -> float:
    from scipy.spatial.distance import jensenshannon
    lo0 = float(min(a[:, 0].min(), b[:, 0].min())); hi0 = float(max(a[:, 0].max(), b[:, 0].max()))
    lo1 = float(min(a[:, 1].min(), b[:, 1].min())); hi1 = float(max(a[:, 1].max(), b[:, 1].max()))
    if hi0 <= lo0 or hi1 <= lo1:
        return 0.0
    pad0 = 1e-6 * (hi0 - lo0); pad1 = 1e-6 * (hi1 - lo1)
    edges0 = np.linspace(lo0 - pad0, hi0 + pad0, num_bins + 1); edges1 = np.linspace(lo1 - pad1, hi1 + pad1, num_bins + 1)
    pa, _, _ = np.histogram2d(a[:, 0], a[:, 1], bins=[edges0, edges1], density=True)
    pb, _, _ = np.histogram2d(b[:, 0], b[:, 1], bins=[edges0, edges1], density=True)
    pa = pa.ravel() / max(pa.sum(), 1e-30); pb = pb.ravel() / max(pb.sum(), 1e-30)
    d = jensenshannon(pa, pb, base=np.e)
    return float(d ** 2) if np.isfinite(d) else float("nan")


def compute_js_divergence(flow_samples: np.ndarray, ref_4d: np.ndarray, param_names: List[str] = None,
                          num_bins: int = 50) -> Dict[str, Any]:
    if param_names is None:
        param_names = PARAMS
    js_per_param = {name: _hist1d_js(flow_samples[:, i], ref_4d[:, i], num_bins=num_bins) for i, name in enumerate(param_names)}
    js_mean = float(np.mean([v for v in js_per_param.values() if np.isfinite(v)]))
    js_2d_pairs = {}
    for i in range(len(param_names)):
        for j in range(i + 1, len(param_names)):
            js_2d_pairs[f"{param_names[i]}_{param_names[j]}"] = _hist2d_js(flow_samples[:, [i, j]], ref_4d[:, [i, j]], num_bins=num_bins)
    return {"js_per_param": js_per_param, "js_mean": js_mean, "js_2d_pairs": js_2d_pairs}
# --------------------------------------------------------------------------- end of copied block


def load_results():
    out = []
    for js in sorted(glob.glob(os.path.join(EV_DIR, "GW*_*_*_*.json"))):
        with open(js) as fh:
            r = json.load(fh)
        if r.get("arm") != "raw":
            continue
        r["npz"] = js.replace(".json", ".npz")
        r.setdefault("bank", "v1"); r.setdefault("peak_rule", "A")
        r["trig_tag"] = f"{r['bank']}{r['peak_rule']}"
        out.append(r)
    return out


def q(v, lo, hi, fmt):
    return f"{fmt.format(v)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import corner

    results = load_results()
    if not results:
        raise SystemExit("no event results in " + EV_DIR)
    refs = {}      # (event, ifo) -> reference dict
    rows = []
    lines = ["# GraviBERTFlow on real events: comparison with GWTC", ""]
    for r in results:
        key = (r["event"], r["ifo"], r["target"])
        if key not in refs:
            pe = gwtc.load_pe(fetch.pe_path(r["event"]), max_samples=20000)
            ref = gwtc.reference_4d(pe, r["ifo"])
            mp = gwtc.median_params(pe)
            at = gwtc.arrival_time(pe, r["ifo"])
            refs[key] = {"pe": pe, "ref": ref, "arrival": at, "median": mp,
                         "snr": gwtc.snr_info(pe, r["ifo"]), "flags": gwtc.in_prior_flags(pe, ref, gwtc.snr_info(pe, r["ifo"]).get(f"{r['ifo']}_matched_filter_abs_snr")),
                         "delta_peak_pe": gwtc.delta_peak(mp["mass_1"], mp["mass_2"], mp["spin_1z"], mp["spin_2z"], mp["iota"])}
        R = refs[key]; ref = R["ref"]; pe = R["pe"]
        d_ref = {"d_L": ref["d_L"], "d_eq": ref["d_eq"]}
        d_primary = "d_eq"
        ref4 = np.column_stack([ref["ref4d_deq"][:, :3], d_ref[d_primary]])
        npz = np.load(r["npz"])
        trig_vs_pe_ms = (r["trigger"]["t_c"] - R["arrival"]["median"]) * 1e3
        for slug in r["final"]:
            smp = npz[f"samples/{slug}"]
            js = compute_js_divergence(smp, ref4)
            js_d = {k: _hist1d_js(smp[:, 3], v) for k, v in d_ref.items()}
            med = np.median(smp, 0); lo = np.percentile(smp, 5, 0); hi = np.percentile(smp, 95, 0)
            rmed = np.median(ref4, 0); rlo = np.percentile(ref4, 5, 0); rhi = np.percentile(ref4, 95, 0)
            inside = [bool(lo[i] <= rmed[i] <= hi[i]) for i in range(4)]
            rows.append({"event": r["event"], "ifo": r["ifo"], "arm": r["arm"], "target": r["target"], "trig": r["trig_tag"], "model": slug, "d_primary": d_primary,
                         "flow_med": med.tolist(), "flow_p05": lo.tolist(), "flow_p95": hi.tolist(),
                         "ref_med": rmed.tolist(), "ref_p05": rlo.tolist(), "ref_p95": rhi.tolist(),
                         "gwtc_median_inside_flow90": inside, "js": js, "js_distance_by_convention": js_d,
                         "trigger_minus_pe_arrival_ms": trig_vs_pe_ms, "trigger": r["trigger"],
                         "window_stats": r["window_stats"]})
        # corner overlay per event/ifo/arm: GWTC + models
        fig = None
        colors = {"ref": "black", "LIGO_transfer_contrastive_N24k_seed271": "C1", "LIGO_transfer_EMA_N24k_seed271": "C0",
                  "LIGO_scratch_N24k_seed271": "C2", "IPhenom_300k_dataset_pretrained_EMA_log": "C3"}
        sub = np.random.default_rng(0).choice(len(ref4), min(5000, len(ref4)), replace=False)
        fig = corner.corner(ref4[sub], labels=LABELS, color="black", plot_datapoints=False, plot_density=False,
                            levels=(0.5, 0.9), hist_kwargs={"density": True}, smooth=1.0)
        for slug in r["final"]:
            smp = npz[f"samples/{slug}"]
            corner.corner(smp, fig=fig, color=colors.get(slug, "C4"), plot_datapoints=False, plot_density=False,
                          levels=(0.5, 0.9), hist_kwargs={"density": True}, smooth=1.0)
        import matplotlib.lines as mlines
        handles = [mlines.Line2D([], [], color="black", label=f"GWTC-2.1 ({pe['key']}), d = {d_primary}")]
        handles += [mlines.Line2D([], [], color=colors.get(s, "C4"), label=s) for s in r["final"]]
        fig.legend(handles=handles, loc="upper right", fontsize=8)
        fig.suptitle(f"{r['event']} {r['ifo']} — arm {r['arm']} — trigger {r['trig_tag']}", y=1.02)
        fig.savefig(os.path.join(EV_DIR, f"corner_{r['event']}_{r['ifo']}_{r['arm']}_{r['target']}_{r['trig_tag']}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        # offset scan figure
        offs = [float(o) for o in r["offsets_ms"]]
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
        for slug in r["scan"][str(offs[0]) if str(offs[0]) in r["scan"] else list(r["scan"])[0]]:
            for i, ax in enumerate(axes):
                m = [r["scan"][k][slug]["median"][i] for k in r["scan"]]
                l = [r["scan"][k][slug]["p05"][i] for k in r["scan"]]; h = [r["scan"][k][slug]["p95"][i] for k in r["scan"]]
                xs = [float(k) for k in r["scan"]]
                ax.plot(xs, m, "o-", ms=3, color=colors.get(slug, "C4"), label=slug); ax.fill_between(xs, l, h, color=colors.get(slug, "C4"), alpha=0.12)
        for i, ax in enumerate(axes):
            ax.axhline(np.median(ref4[:, i]), color="k", ls="--", lw=1)
            ax.set_xlabel("placement offset [ms]"); ax.set_title(LABELS[i]); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6)
        fig.suptitle(f"{r['event']} {r['ifo']} {r['arm']} trigger {r['trig_tag']}: offset scan (dashed = GWTC median)")
        fig.tight_layout(); fig.savefig(os.path.join(EV_DIR, f"scan_{r['event']}_{r['ifo']}_{r['arm']}_{r['target']}_{r['trig_tag']}.png"), dpi=110); plt.close(fig)

    # ---------------- report
    with open(os.path.join(C.ANALYSIS_ROOT, "compare_rows.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    lines += ["## Reference (GWTC-2.1, for comparison only)", "",
              "| event | IFO | target | SNR_mf | m1_det | m2_det | χeff | d_L | d_eq | δ_peak(PE med) ms | trigger − PE arrival ms | in-prior |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for r in results:
        key = (r["event"], r["ifo"], r["target"])
        if key in seen:
            continue
        seen.add(key); R = refs[key]; ref = R["ref"]; mp = R["median"]
        snr = R["snr"].get(f"{r['ifo']}_matched_filter_abs_snr", float("nan"))
        trig = [x for x in rows if x["event"] == r["event"] and x["ifo"] == r["ifo"] and x["arm"] == "raw" and x["trig"] == "v1A" and x["target"] == r["target"]]
        tvp = trig[0]["trigger_minus_pe_arrival_ms"] if trig else float("nan")
        flags = R["flags"]; ok = all(v for k, v in flags.items() if isinstance(v, bool))
        lines.append(f"| {r['event']} | {r['ifo']} | {r['target']} | {snr:.1f} | {mp['mass_1']:.1f} | {mp['mass_2']:.1f} | {mp['chi_eff']:+.2f} | {np.median(ref['d_L']):.0f} | {np.median(ref['d_eq']):.0f} | "
                     f"{R['delta_peak_pe']['delta_peak_s']*1e3:+.1f} | {tvp:+.2f} | {'yes' if ok else 'NO'} |")
    lines += ["", "## Posteriors (median [5 %, 95 %]); ✓ = GWTC median inside the flow 90 % interval", ""]
    for arm, trig, tgt in [(a, t, g) for a in ("raw",) for t in sorted({x["trig"] for x in rows}) for g in ("design", "et")]:
        sub = [x for x in rows if x["arm"] == arm and x["trig"] == trig and x["target"] == tgt]
        if not sub:
            continue
        lines += [f"### arm = {arm}, trigger = {trig}, target PSD = {tgt}  (distance reference = {sub[0]['d_primary']})", "",
                  "| event | IFO | model | m1 flow | m1 GWTC | m2 flow | m2 GWTC | χeff flow | χeff GWTC | d flow | d GWTC | inside | JSD m1/m2/χ/d | JSD d (d_L, d_eq) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in sub:
            f, fl, fh = x["flow_med"], x["flow_p05"], x["flow_p95"]; g, gl, gh = x["ref_med"], x["ref_p05"], x["ref_p95"]
            ins = "".join("✓" if b else "✗" for b in x["gwtc_median_inside_flow90"])
            jsp = x["js"]["js_per_param"]; jd = x["js_distance_by_convention"]
            short = x["model"].replace("LIGO_transfer_", "").replace("_N24k_seed271", "").replace("LIGO_", "").replace("IPhenom_300k_dataset_pretrained_EMA_log", "ET-Teacher")
            lines.append(f"| {x['event'][:8]} | {x['ifo']} | {short} | {q(f[0],fl[0],fh[0],'{:.1f}')} | {q(g[0],gl[0],gh[0],'{:.1f}')} | {q(f[1],fl[1],fh[1],'{:.1f}')} | {q(g[1],gl[1],gh[1],'{:.1f}')} | "
                         f"{q(f[2],fl[2],fh[2],'{:+.2f}')} | {q(g[2],gl[2],gh[2],'{:+.2f}')} | {q(f[3],fl[3],fh[3],'{:.0f}')} | {q(g[3],gl[3],gh[3],'{:.0f}')} | {ins} | "
                         f"{jsp['mass1']:.3f}/{jsp['mass2']:.3f}/{jsp['chi_eff']:.3f}/{jsp['distance']:.3f} | {jd['d_L']:.3f}, {jd['d_eq']:.3f} |")
        lines.append("")
    # H1 vs L1 consistency
    lines += ["## H1 vs L1 consistency (same model, JSD between the posteriors; median difference m1/m2)", "", "| event | arm/trigger | model | JSD m1/m2/χ/d | Δmedian m1 | Δmedian m2 |", "|---|---|---|---|---|---|"]
    for r in results:
        if r["ifo"] != "H1":
            continue
        partner = [x for x in results if x["event"] == r["event"] and x["ifo"] == "L1" and x["arm"] == r["arm"] and x["trig_tag"] == r["trig_tag"] and x["target"] == r["target"]]
        if not partner:
            continue
        a = np.load(r["npz"]); b = np.load(partner[0]["npz"])
        for slug in r["final"]:
            if f"samples/{slug}" not in b:
                continue
            js = compute_js_divergence(a[f"samples/{slug}"], b[f"samples/{slug}"])["js_per_param"]
            dm = np.median(a[f"samples/{slug}"], 0) - np.median(b[f"samples/{slug}"], 0)
            short = slug.replace("LIGO_transfer_", "").replace("_N24k_seed271", "").replace("LIGO_", "")
            lines.append(f"| {r['event'][:8]} | {r['arm']}/{r['trig_tag']} | {short} | {js['mass1']:.3f}/{js['mass2']:.3f}/{js['chi_eff']:.3f}/{js['distance']:.3f} | {dm[0]:+.1f} | {dm[1]:+.1f} |")
    lines += ["", "JSD in nats, 50-bin histograms (maximum ln 2 = 0.693).",
              f"Figures: corner_<event>_<ifo>_<arm>.png, scan_<event>_<ifo>_<arm>.png in {EV_DIR}."]
    with open(os.path.join(C.ANALYSIS_ROOT, "compare_gwtc.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
