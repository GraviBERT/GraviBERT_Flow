"""
Real GWOSC strain -> the training window.

Pipeline (per event, per detector):
  1. estimate_psd      Welch median PSD off-source (two 512 s chunks, event excluded);
                       used only by the matched-filter trigger, the strain is not modified
  2. segment_around    64 s raw segment centred on the coarse public GPS
  3. crop_window       16384 samples with the merger peak at index 14746
  4. _common.to_flow_input   * 1e21, float32
"""
from __future__ import annotations

import numpy as np
from pycbc.psd import welch as _pycbc_welch
from pycbc.types import TimeSeries

from real_events._common import DT, FS, N_SAMPLES, PEAK_IDX, SEG_S

PSD_SEG_S = 4.0                      # Welch segment -> delta_f = 0.25 Hz (as aLIGO_PSD.txt)


def estimate_psd(s: dict, t_event: float, chunk_s: float = 512.0, gap_s: float = 16.0,
                 seg_s: float = PSD_SEG_S) -> tuple[np.ndarray, np.ndarray]:
    """
    Median-Welch PSD from two off-source chunks [t_ev-gap-chunk, t_ev-gap] and
    [t_ev+gap, t_ev+gap+chunk] (each ~2*chunk/seg segments, Hann, 50 % overlap,
    pycbc median bias correction), averaged.  Returns (freqs, psd) at delta_f = 1/seg_s.
    """
    x, t0, dt = s["x"], s["t0"], s["dt"]
    seg_len, stride = int(seg_s * FS), int(seg_s * FS) // 2
    t_end = t0 + len(x) * dt
    # candidate chunks: one before, one after; if the file is too short on one side,
    # take a second chunk on the other side (GWOSC files are not centred on the event)
    def _finite(a):
        i0 = int(round((a - t0) / dt)); i1 = i0 + int(chunk_s * FS)
        return a >= t0 and a + chunk_s <= t_end and np.all(np.isfinite(x[i0:i1]))
    cands = [t_event - gap_s - chunk_s, t_event + gap_s,
             t_event - gap_s - 2 * chunk_s, t_event + gap_s + chunk_s,
             t_event - gap_s - 3 * chunk_s, t_event + gap_s + 2 * chunk_s]
    starts = [a for a in cands if _finite(a)][:2]
    if not starts:
        raise ValueError("no NaN-free off-source PSD chunk fits in the strain file")
    psds = []
    for a in starts:
        i0 = int(round((a - t0) / dt)); i1 = i0 + int(chunk_s * FS)
        chunk = x[i0:i1]
        ts = TimeSeries(chunk, delta_t=dt)
        p = _pycbc_welch(ts, seg_len=seg_len, seg_stride=stride, window="hann", avg_method="median")
        psds.append(np.array(p))
        freqs = np.array(p.sample_frequencies)
    return freqs, np.mean(psds, axis=0)


def psd_on_grid(freqs_src: np.ndarray, psd_src: np.ndarray, freqs_dst: np.ndarray) -> np.ndarray:
    """log10-PSD linear-in-f interpolation (0.25 Hz Welch grid -> 1/64 Hz segment grid)."""
    ok = psd_src > 0
    lp = np.interp(freqs_dst, freqs_src[ok], np.log10(psd_src[ok]))
    return 10 ** lp


def segment_around(s: dict, t_center: float, seg_s: float = SEG_S) -> tuple[np.ndarray, float]:
    """Raw strain segment of seg_s seconds centred on t_center; returns (x_seg, t_seg0)."""
    n = int(seg_s * FS)
    i0 = int(round((t_center - s["t0"]) / s["dt"])) - n // 2
    if i0 < 0 or i0 + n > len(s["x"]):
        raise ValueError("segment outside the strain file")
    seg = s["x"][i0:i0 + n]
    if not np.all(np.isfinite(seg)):
        raise ValueError("NaN inside the analysis segment")
    return seg.copy(), s["t0"] + i0 * s["dt"]


def crop_window(y_seg: np.ndarray, t_seg0: float, t_peak: float) -> tuple[np.ndarray, float]:
    """16384-sample window whose index PEAK_IDX is the sample nearest t_peak. Returns (win, residual_s)."""
    k = (t_peak - t_seg0) * FS
    k_int = int(round(k))
    i0 = k_int - PEAK_IDX
    if i0 < 0 or i0 + N_SAMPLES > len(y_seg):
        raise ValueError("window outside the segment")
    return y_seg[i0:i0 + N_SAMPLES].copy(), (k - k_int) * DT
