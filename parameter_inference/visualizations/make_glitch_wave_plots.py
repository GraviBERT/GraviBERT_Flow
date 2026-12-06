# -*- coding: utf-8 -*-
"""Three random v3-style waveforms: clean signal / noise / signal+glitch / all combined.

Illustration for the glitch-robustness experiment (docs/experiments/glitch-robustness.md).
Uses the functions of data_tools/inject_glitches.py directly, so the figures match the
injected datasets. Requires pycbc.

Usage:   python -m visualizations.make_glitch_wave_plots <output_dir>   (from parameter_inference/)
Output:  <output_dir>/wave_{1,2,3}.png
"""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_tools.inject_glitches import (load_et_psd_grid, mf_sigma, sine_gaussian,
                             T_PEAK, PEAK_IDX, N_SAMPLES, FS, TIME)
from pycbc.waveform import get_td_waveform
from pycbc.noise import noise_from_psd
from pycbc.types import FrequencySeries
from pycbc.filter import highpass as pycbc_highpass

psd = load_et_psd_grid(str(Path(__file__).resolve().parents[1] / 'ETB_PSD.txt'))
psd_fs = FrequencySeries(psd.astype(np.float64), delta_f=0.25)
rng = np.random.default_rng(777)
S = sys.argv[1]

for w in range(3):
    # --- random system (v3-like prior) + random glitch from the experiment's prior ---
    m1 = rng.uniform(15, 85); m2 = rng.uniform(max(5, 0.4*m1), m1)
    snr_sig = rng.uniform(8, 30)
    f0 = rng.uniform(80, 300); Q = rng.uniform(5, 40); snr_g = rng.uniform(5, 35)
    phase = rng.uniform(0, 2*np.pi)
    st = Q/(np.sqrt(2)*np.pi*f0)
    place = "inside" if rng.random() < 0.5 else "outside"
    t0 = rng.uniform(T_PEAK-0.15, T_PEAK+0.15) if place == "inside" \
         else rng.uniform(3*st, T_PEAK-0.5)

    # signal: IMRPhenomD, peak at sample 14746, scaled to the target SNR
    hp, _ = get_td_waveform(approximant='IMRPhenomD', mass1=m1, mass2=m2,
                            spin1z=0.1, spin2z=-0.05, distance=1000.0,
                            delta_t=1/FS, f_lower=10.0)
    h = hp.numpy(); pk = int(np.argmax(np.abs(h)))
    win = np.zeros(N_SAMPLES); s0 = pk - PEAK_IDX
    if s0 >= 0:
        seg = h[s0:s0+N_SAMPLES]; win[:len(seg)] = seg
    else:
        seg = h[:min(len(h), s0+N_SAMPLES)]; win[-s0:-s0+len(seg)] = seg[:N_SAMPLES+s0]
    win *= snr_sig / mf_sigma(win, psd)

    # noise: ET-B, highpass 10 Hz, interior slice (as in the generator)
    nr = noise_from_psd(int(N_SAMPLES*1.5), 1/FS, psd_fs, seed=900+w)
    noise = pycbc_highpass(nr, 10.0).numpy()[N_SAMPLES//4:N_SAMPLES//4+N_SAMPLES]

    # glitch exactly as in the injector
    g1, _ = sine_gaussian(t0, f0, Q, phase)
    glitch = (snr_g / mf_sigma(g1, psd)) * g1

    total = win + noise + glitch
    sc = 1e21

    fig, axes = plt.subplots(4, 1, figsize=(11, 8.2), sharex=True)
    rows = [
        (win*sc, "#0072B2", f"clean signal  (m1={m1:.0f}, m2={m2:.0f} M☉, SNR={snr_sig:.0f})"),
        (noise*sc, "0.55", "noise (ET-B, highpass 10 Hz)"),
        ((win+glitch)*sc, None, f"clean signal + glitch  ({place}: f0={f0:.0f} Hz, Q={Q:.1f}, SNR={snr_g:.1f}, t0={t0:.2f} s)"),
        (total*sc, "#009E73", "all combined (signal + noise + glitch)"),
    ]
    for r, (y, c, title) in enumerate(rows):
        ax = axes[r]
        if r == 2:
            ax.plot(TIME, (win+glitch)*sc, color="#0072B2", lw=0.7)
            ax.plot(TIME, glitch*sc, color="#D55E00", lw=0.9, alpha=0.85, label="glitch")
            ax.legend(fontsize=7, loc="upper left")
        else:
            ax.plot(TIME, y, color=c, lw=0.5 if r == 3 else 0.7)
        ax.axvline(T_PEAK, color="k", ls=":", lw=0.8)
        ax.axvline(t0, color="#D55E00", ls="--", lw=0.8, alpha=0.7)
        ax.set_title(title, size=9, loc="left")
        ax.set_ylabel("strain ×1e21", size=8)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("t [s]", size=9)
    fig.suptitle(f"Waveform #{w+1}: dotted = peak (t={T_PEAK:.2f} s), dashed = glitch t0", size=10)
    fig.tight_layout()
    fig.savefig(f"{S}/wave_{w+1}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wave {w+1}: m=({m1:.0f},{m2:.0f}) SNRsig={snr_sig:.1f} | glitch {place} f0={f0:.0f} Q={Q:.1f} SNR={snr_g:.1f} t0={t0:.2f}")
