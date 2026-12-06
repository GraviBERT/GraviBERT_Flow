"""
GWTC PE release reader (PESummary HDF5 via h5py only) + alignment/reference helpers.

  pe = load_pe(path)                       -> dict(samples={name: array}, key, psds={ifo: (f, psd)}, fields)
  t_arr, spread = arrival_time(pe, ifo)    -> detector arrival time of the coalescence (median, p5, p95)
  dpk = delta_peak(m1, m2, s1z, s2z, iota) -> argmax|h+| time relative to the LAL coalescence time (s)
  ref = reference_4d(pe, ifo)              -> [N,4] (m1_det, m2_det, chi_eff, d_eq) + d_L
"""
from __future__ import annotations

import h5py
import numpy as np
from pycbc.detector import Detector
from pycbc.waveform import get_td_waveform

from real_events._common import DT, F_HP, load_manifest

REQUIRED = ("mass_1", "mass_2", "chi_eff", "luminosity_distance", "geocent_time", "ra", "dec", "psi")


def load_pe(path: str, key: str | None = None, max_samples: int | None = None, rng_seed: int = 0) -> dict:
    prefs = load_manifest()["pe_key_preference"]
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        if key is None:
            key = next((k for k in prefs if k in keys), None)
            if key is None:
                raise KeyError(f"none of {prefs} in {keys}")
        grp = f[key]
        ds = grp["posterior_samples"]
        names = list(ds.dtype.names)
        arr = ds[()]
        missing = [r for r in REQUIRED if r not in names]
        if missing:
            raise KeyError(f"{path}:{key} lacks required fields {missing}; has {names}")
        psds = {}
        if "psds" in grp:
            for ifo in grp["psds"].keys():
                a = grp["psds"][ifo][()]
                psds[ifo] = (a[:, 0].astype(float), a[:, 1].astype(float))
        meta = {}
        if "meta_data" in grp and "meta_data" in grp["meta_data"]:
            for k in grp["meta_data"]["meta_data"].keys():
                try:
                    v = grp["meta_data"]["meta_data"][k][()]
                    meta[k] = v.decode() if isinstance(v, bytes) else v
                except Exception:
                    pass
    idx = np.arange(len(arr))
    if max_samples and len(arr) > max_samples:
        idx = np.random.default_rng(rng_seed).choice(len(arr), max_samples, replace=False)
    samples = {n: np.asarray(arr[n][idx]) for n in names}
    # detector-frame sanity: mass_1 ~ mass_1_source * (1+z)
    if "mass_1_source" in samples and "redshift" in samples:
        rel = np.abs(samples["mass_1"] - samples["mass_1_source"] * (1 + samples["redshift"])) / samples["mass_1"]
        if np.median(rel) > 1e-3:
            raise ValueError("mass_1 does not look detector-frame (mass_1_source*(1+z) mismatch)")
    return {"samples": samples, "key": key, "keys": keys, "psds": psds, "fields": names,
            "n": len(idx), "meta": meta, "path": path}


def iota_of(pe: dict) -> np.ndarray:
    s = pe["samples"]
    for k in ("iota", "theta_jn"):
        if k in s:
            return s[k]
    raise KeyError("neither iota nor theta_jn in PE samples")


def arrival_time(pe: dict, ifo: str) -> dict:
    """Coalescence (LAL t_c) arrival time at the detector: median + 90 % spread, per-sample array."""
    s = pe["samples"]
    det = Detector(ifo)
    tg = s["geocent_time"]
    delays = np.array([det.time_delay_from_earth_center(float(r), float(d), float(t))
                       for r, d, t in zip(s["ra"], s["dec"], tg)])
    t_calc = tg + delays
    out = {"t_from_geocent": t_calc}
    key = f"{ifo}_time"
    if key in s:
        out["t_field"] = s[key]
        out["field_minus_calc_ms_median"] = float(np.median(s[key] - t_calc) * 1e3)
        t = s[key]
    else:
        t = t_calc
    out.update({"median": float(np.median(t)), "p05": float(np.percentile(t, 5)),
                "p95": float(np.percentile(t, 95)), "t": t})
    return out


def delta_peak(m1: float, m2: float, s1z: float, s2z: float, iota: float,
               approximant: str = "IMRPhenomD", f_lower: float = F_HP, coa_phase: float = 0.0) -> dict:
    """
    argmax|h+| relative to the LAL coalescence time (t=0 of get_td_waveform), plus the
    envelope-peak time, using the generator's exact waveform call.
    """
    hp, hc = get_td_waveform(approximant=approximant, mass1=m1, mass2=m2, spin1z=s1z, spin2z=s2z,
                             inclination=iota, distance=1000.0, delta_t=DT, f_lower=f_lower,
                             coa_phase=coa_phase)
    hp_a, hc_a = np.array(hp), np.array(hc)
    t = np.array(hp.sample_times)
    i_pk = int(np.argmax(np.abs(hp_a)))
    i_env = int(np.argmax(np.sqrt(hp_a ** 2 + hc_a ** 2)))
    return {"delta_peak_s": float(t[i_pk]), "delta_env_s": float(t[i_env]),
            "duration_s": float(len(hp_a) * DT)}


def median_params(pe: dict) -> dict:
    s = pe["samples"]
    p = {k: float(np.median(s[k])) for k in ("mass_1", "mass_2", "chi_eff", "luminosity_distance")}
    for k in ("spin_1z", "spin_2z"):
        p[k] = float(np.median(s[k])) if k in s else 0.0
    p["iota"] = float(np.median(iota_of(pe)))
    return p


def antenna(ifo: str, ra, dec, psi, t_gps) -> tuple[np.ndarray, np.ndarray]:
    det = Detector(ifo)
    fp, fc = [], []
    for r, d, p, t in zip(ra, dec, psi, t_gps):
        a, b = det.antenna_pattern(float(r), float(d), float(p), float(t))
        fp.append(a); fc.append(b)
    return np.array(fp), np.array(fc)


def reference_4d(pe: dict, ifo: str) -> dict:
    """
    Reference posterior in the model's 4D space.  d_eq is the distance at which pure h+
    (the training signal) has the same 22-mode amplitude as the detector strain
    F+ a h+ + Fx b hx with a=(1+cos^2 i)/2, b=cos i:  d_eq = d_L * a / sqrt(F+^2 a^2 + Fx^2 b^2).
    """
    s = pe["samples"]
    iota = iota_of(pe)
    fp, fc = antenna(ifo, s["ra"], s["dec"], s["psi"], s["geocent_time"])
    a = (1 + np.cos(iota) ** 2) / 2
    b = np.cos(iota)
    R = np.sqrt(fp ** 2 * a ** 2 + fc ** 2 * b ** 2)
    d_eq = s["luminosity_distance"] * a / R
    ref = np.column_stack([s["mass_1"], s["mass_2"], s["chi_eff"], d_eq])
    return {"ref4d_deq": ref, "d_L": s["luminosity_distance"], "d_eq": d_eq, "fp": fp, "fc": fc,
            "amp_ratio_R_over_a": R / a, "iota": iota}


def snr_info(pe: dict, ifo: str) -> dict:
    s = pe["samples"]
    out = {}
    for k in (f"{ifo}_matched_filter_snr", f"{ifo}_optimal_snr", f"{ifo}_matched_filter_abs_snr",
              "network_matched_filter_snr", "network_optimal_snr"):
        if k in s:
            v = np.abs(s[k]) if np.iscomplexobj(s[k]) else s[k]
            out[k] = float(np.median(v))
    return out


def in_prior_flags(pe: dict, ref: dict, snr_med: float | None) -> dict:
    s = pe["samples"]
    mc = (s["mass_1"] * s["mass_2"]) ** 0.6 / (s["mass_1"] + s["mass_2"]) ** 0.2
    f = {
        "m1_det_le_100": float(np.median(s["mass_1"])) <= 100,
        "m2_det_ge_5": float(np.median(s["mass_2"])) >= 5,
        "mc_det_ge_11.45": float(np.median(mc)) >= 11.45,
        "abs_chieff_le_0.4": abs(float(np.median(s["chi_eff"]))) <= 0.4,
        "d_eq_in_370_6300": 370 <= float(np.median(ref["d_eq"])) <= 6300,
    }
    if snr_med is not None:
        f["snr_15_30"] = 15 <= snr_med <= 30
    f["mc_det_median"] = float(np.median(mc))
    return f
