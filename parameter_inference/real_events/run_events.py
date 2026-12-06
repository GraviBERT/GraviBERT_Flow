"""
Run GraviBERTFlow on raw GWOSC strain with a catalogue-free matched-filter alignment.

Per event x IFO:
  1. PSD off-source (Welch median), 64 s segment centred on the COARSE public GPS
  2. the training highpass(10) only; the strain itself is not modified otherwise
  3. trigger: template-bank matched filter (measured PSD) in +-0.5 s of the coarse GPS
     -> t_c, template delta_peak.  No catalogue parameter is used.
  4. window with the peak at index 14746 (+ offset scan -8..+8 ms as a sensitivity diagnostic)
  5. posterior samples from every model at the operating point (offset 0), saved as .npz

    python -m real_events.run_events --events all --ifos H1,L1
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from real_events import _common as C
from real_events import condition, fetch, trigger


ARM = "raw"
# Output tag suffix: "_design" = the models were trained on the aLIGO design PSD.
TARGET = "design"


def analyse(event: str, ifo: str, loaders: dict, offsets_ms, n_samples: int,
            n_final: int, out_dir: str, bank: str = "v1", peak_rule: str = "A") -> dict:
    arm, target = ARM, TARGET
    s = fetch.load_strain(event, ifo); ev = fetch._event(event); t_coarse = ev["gps_coarse"]
    q = fetch.quality_ok(s, t_coarse - 2, t_coarse + 2)
    psd_f, psd_w = condition.estimate_psd(s, t_coarse)
    seg, t_seg0 = condition.segment_around(s, t_coarse)
    y = C.highpass_like_generator(seg, C.F_HP)
    psd_mf = condition.psd_on_grid(psd_f, psd_w, np.fft.rfftfreq(C.SEG_N, C.DT))
    sign = -1.0 if peak_rule == "Bm" else 1.0
    trg = trigger.run_trigger(y, t_seg0, None, psd_mf, t_coarse, bank=bank, phase_sign=sign)
    t_peak = trg["t_peak"] if peak_rule == "A" else trg["t_peak_phase"]
    res = {"event": event, "ifo": ifo, "arm": arm, "target": target, "bank": bank, "peak_rule": peak_rule,
           "dq": {k: v for k, v in q.items() if not k.startswith("_")},
           "trigger": {k: v for k, v in trg.items() if k != "bank"},
           "trigger_bank_top5": sorted(trg["bank"], key=lambda r: -r[3])[:5], "t_peak": t_peak,
           "offsets_ms": list(offsets_ms), "scan": {}, "final": {}}
    # on-source statistics of the window outside +-0.5 s of the peak
    win0, resid = condition.crop_window(y, t_seg0, t_peak)
    mask = np.abs(np.arange(C.N_SAMPLES) - C.PEAK_IDX) > int(0.5 * C.FS)
    from scipy.stats import kurtosis
    res["window_stats"] = {"rms_x1e21": float(win0.std() * 1e21), "rms_offpeak_x1e21": float(win0[mask].std() * 1e21),
                           "kurtosis_offpeak": float(kurtosis(win0[mask], fisher=False)), "subsample_resid_ms": resid * 1e3}
    for off in offsets_ms:
        win, _ = condition.crop_window(y, t_seg0, t_peak + off * 1e-3)
        x = C.to_flow_input(win)
        res["scan"][str(off)] = {}
        for slug, L in loaders.items():
            smp, lp, _ = C.draw_posterior(L, x, n_samples)
            res["scan"][str(off)][slug] = {"median": np.median(smp, 0).tolist(), "p05": np.percentile(smp, 5, 0).tolist(),
                                           "p95": np.percentile(smp, 95, 0).tolist(), "mean_logprob": float(lp.mean())}
    x0 = C.to_flow_input(win0)
    npz = {"window_x1e21": x0, "t_peak": t_peak, "t_seg0": t_seg0}
    for slug, L in loaders.items():
        smp, lp, _ = C.draw_posterior(L, x0, n_final)
        npz[f"samples/{slug}"] = smp; npz[f"logprob/{slug}"] = lp
        res["final"][slug] = {"median": np.median(smp, 0).tolist(), "p05": np.percentile(smp, 5, 0).tolist(),
                              "p95": np.percentile(smp, 95, 0).tolist(), "mean": smp.mean(0).tolist(), "std": smp.std(0).tolist()}
    tag = f"{event}_{ifo}_{arm}_{target}" + ("" if (bank, peak_rule) == ("v1", "A") else f"_{bank}{peak_rule}")
    np.savez_compressed(os.path.join(out_dir, tag + ".npz"), **npz)
    with open(os.path.join(out_dir, tag + ".json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[events] {tag}: trigger m1={trg['m1']:.1f} m2={trg['m2']:.1f} snr={trg['snr']:.1f} t_c={trg['t_c']:.4f} "
          f"delta_peak={trg['delta_peak_s']*1e3:+.1f} ms | window rms {res['window_stats']['rms_x1e21']:.3f} kurt {res['window_stats']['kurtosis_offpeak']:.2f}")
    for slug in loaders:
        m, lo, hi = res["final"][slug]["median"], res["final"][slug]["p05"], res["final"][slug]["p95"]
        print(f"   {slug}: m1 {m[0]:.1f} [{lo[0]:.1f},{hi[0]:.1f}]  m2 {m[1]:.1f} [{lo[1]:.1f},{hi[1]:.1f}]  "
              f"chi {m[2]:+.2f} [{lo[2]:+.2f},{hi[2]:+.2f}]  d {m[3]:.0f} [{lo[3]:.0f},{hi[3]:.0f}]")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="all"); ap.add_argument("--ifos", default="H1,L1")
    ap.add_argument("--models", default="ligo"); ap.add_argument("--offsets", default="-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8")
    ap.add_argument("--num_samples", type=int, default=1500); ap.add_argument("--n_final", type=int, default=5000)
    ap.add_argument("--bank", default="v1", choices=["v1", "v2"]); ap.add_argument("--peak_rule", default="A", choices=["A", "Bp", "Bm"])
    args = ap.parse_args()
    import torch; torch.set_num_threads(4)
    slugs = C.LIGO_MODELS if args.models == "ligo" else (list(C.MODELS) if args.models == "all" else args.models.split(","))
    loaders = {s: C.load_model(s) for s in slugs}
    events = [e["name"] for e in C.load_manifest()["events"]] if args.events == "all" else args.events.split(",")
    out_dir = os.path.join(C.ANALYSIS_ROOT, "events"); os.makedirs(out_dir, exist_ok=True)
    offsets = [float(o) for o in args.offsets.split(",")]
    for ev in events:
        for ifo in args.ifos.split(","):
            t = time.time()
            try:
                analyse(ev, ifo, loaders, offsets, args.num_samples, args.n_final, out_dir,
                        bank=args.bank, peak_rule=args.peak_rule)
            except Exception as e:
                print(f"[events] {ev} {ifo} {ARM}: FAILED {type(e).__name__}: {e}")
            print(f"   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
