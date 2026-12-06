"""
Leak-free trigger: a coarse IMRPhenomD template bank + matched filter on the
64 s segment (measured PSD).  Gives (a) the coalescence time t_c of the
best template and (b) the template's own delta_peak (argmax|h+| relative to
its t=0), so the window can be placed WITHOUT any catalogue parameter.
Only the coarse public event GPS (0.1 s) restricts the search to +-search_half_s.

    trig = run_trigger(y_seg, t_seg0, psd_freqs, psd, t_coarse)
    t_peak = trig["t_c"] + trig["delta_peak_s"]      # -> condition.crop_window(...)
"""
from __future__ import annotations

import numpy as np
from pycbc.filter import matched_filter, sigmasq
from pycbc.types import FrequencySeries, TimeSeries
from pycbc.waveform import get_fd_waveform, get_td_waveform

from real_events._common import DT, F_HP, FS, SEG_N

# bank v1: total mass x mass ratio, zero spins (83 templates); covers m1,m2 in [5,100]
# bank v2: finer mass grid x aligned spin chi in {-0.3, 0, +0.3} (~1000 templates)
BANKS = {
    "v1": dict(mtot=np.geomspace(20.0, 200.0, 14), q=np.array([1.0, 0.8, 0.6, 0.45, 0.33, 0.25, 0.18, 0.12]), chi=np.array([0.0])),
    "v2": dict(mtot=np.geomspace(20.0, 200.0, 28), q=np.geomspace(1.0, 0.1, 14), chi=np.array([-0.3, 0.0, 0.3])),
}


def bank_params(bank: str = "v1"):
    b = BANKS[bank]
    out = []
    for M in b["mtot"]:
        for q in b["q"]:
            m2 = M / (1 + 1 / q); m1 = M - m2
            if 5.0 <= m2 <= m1 <= 100.0:
                for chi in b["chi"]:
                    out.append((float(m1), float(m2), float(chi)))
    return out


_TD_CACHE = {}


def _td_template(m1: float, m2: float, chi: float = 0.0):
    key = (round(m1, 3), round(m2, 3), round(chi, 3))
    if key not in _TD_CACHE:
        hp, hc = get_td_waveform(approximant="IMRPhenomD", mass1=m1, mass2=m2, spin1z=chi, spin2z=chi,
                                 inclination=0.0, distance=1000.0, delta_t=DT, f_lower=F_HP)
        _TD_CACHE[key] = (np.array(hp), np.array(hc), np.array(hp.sample_times))
    return _TD_CACHE[key]


def template_delta_peak(m1: float, m2: float, chi: float = 0.0, phase: float | None = None, sign: float = 1.0) -> float:
    """
    argmax|h| time relative to t=0 for the generator's TD call (iota=0).
    phase=None: plain h+ (the generator's phase-0 rule).  Otherwise the matched-filter
    phase is used to rotate the template, h = cos(phase) h+ + sign*sin(phase) hx, which
    tracks the peak of the actual (phase-shifted) signal.  `sign` is a convention that must
    be calibrated on synthetic injections, never on real data.
    """
    hp, hc, t = _td_template(m1, m2, chi)
    h = hp if phase is None else np.cos(phase) * hp + sign * np.sin(phase) * hc
    return float(t[int(np.argmax(np.abs(h)))])


def run_trigger(y_seg: np.ndarray, t_seg0: float, psd_freqs: np.ndarray, psd: np.ndarray,
                t_coarse: float, search_half_s: float = 0.5, f_lower: float = F_HP,
                bank: str = "v1", phase_sign: float = 1.0) -> dict:
    """
    Matched filter of every bank template against the segment with the given PSD
    (on the segment's 1/64 Hz grid).  Returns the best template, its coalescence
    time t_c (pycbc convention: template t=0), peak |SNR|, the complex phase, and
    delta_peak_s of that template.  psd must be on rfftfreq(SEG_N) grid.
    """
    n = len(y_seg)
    if n != SEG_N:
        raise ValueError("segment must be 64 s")
    df = 1.0 / (n * DT)
    data = TimeSeries(np.asarray(y_seg, dtype=np.float64), delta_t=DT, epoch=t_seg0)
    psd_fs = FrequencySeries(np.asarray(psd, dtype=np.float64), delta_f=df)
    lo = int(round((t_coarse - search_half_s - t_seg0) * FS)); hi = int(round((t_coarse + search_half_s - t_seg0) * FS))
    best = None
    rows = []
    for m1, m2, chi in bank_params(bank):
        hp, _ = get_fd_waveform(approximant="IMRPhenomD", mass1=m1, mass2=m2, spin1z=chi, spin2z=chi,
                                delta_f=df, f_lower=f_lower, distance=1000.0)
        hp.resize(len(psd_fs))
        snr = matched_filter(hp, data, psd=psd_fs, low_frequency_cutoff=f_lower)
        seg = np.array(snr)[lo:hi]
        k = int(np.argmax(np.abs(seg)))
        val = abs(seg[k]); ph = float(np.angle(seg[k]))
        t_c = float(snr.sample_times[lo + k])
        rows.append((m1, m2, chi, val, t_c, ph))
        if best is None or val > best["snr"]:
            best = {"m1": m1, "m2": m2, "chi": chi, "snr": float(val), "t_c": t_c, "phase": ph}
    best["delta_peak_s"] = template_delta_peak(best["m1"], best["m2"], best["chi"])
    best["delta_peak_phase_s"] = template_delta_peak(best["m1"], best["m2"], best["chi"], phase=best["phase"], sign=phase_sign)
    best["t_peak"] = best["t_c"] + best["delta_peak_s"]                  # rule A: phase-0 template peak
    best["t_peak_phase"] = best["t_c"] + best["delta_peak_phase_s"]      # rule B: phase-rotated template peak
    best["bank"] = rows
    best["bank_name"] = bank
    return best
