# -*- coding: utf-8 -*-
"""Sine-Gaussian glitch widths: narrowest to widest in the prior, plus one outside it.

    python -m visualizations.make_glitch_widths_plot <output_dir>
"""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from data_tools.inject_glitches import load_et_psd_grid, mf_sigma, sine_gaussian, T_PEAK, PEAK_IDX, N_SAMPLES, FS, TIME
from pycbc.waveform import get_td_waveform
from pycbc.noise import noise_from_psd
from pycbc.types import FrequencySeries
from pycbc.filter import highpass as pycbc_highpass

psd = load_et_psd_grid(str(Path(__file__).resolve().parents[1] / 'ETB_PSD.txt'))
psd_fs = FrequencySeries(psd.astype(np.float64), delta_f=0.25)
S = sys.argv[1]

# one host event for all cases (36+29 Msun, SNR 20)
hp,_ = get_td_waveform(approximant='IMRPhenomD', mass1=36, mass2=29, spin1z=0.1,
                       spin2z=-0.05, distance=1000.0, delta_t=1/FS, f_lower=10.0)
h = hp.numpy(); pk = int(np.argmax(np.abs(h)))
win = np.zeros(N_SAMPLES); s0 = pk - PEAK_IDX
seg = h[s0:s0+N_SAMPLES] if s0>=0 else h
if s0>=0: win[:len(seg)]=seg
else: win[-s0:-s0+len(seg)]=seg[:N_SAMPLES+s0]
win *= 20.0/mf_sigma(win, psd)
nr = noise_from_psd(int(N_SAMPLES*1.5), 1/FS, psd_fs, seed=555)
noise = pycbc_highpass(nr, 10.0).numpy()[N_SAMPLES//4:N_SAMPLES//4+N_SAMPLES]

cases = [
    ("narrowest in prior", 300.0,  5.0, True),
    ("typical",            150.0, 15.0, True),
    ("widest in prior",     80.0, 40.0, True),
    ("f0 below the prior",  40.0, 40.0, False),
]
T0, SNR_G = 2.0, 25.0
fig, axes = plt.subplots(len(cases), 2, figsize=(12.5, 2.5*len(cases)))
for r,(name,f0,Q,inprior) in enumerate(cases):
    g1, st = sine_gaussian(T0, f0, Q, 0.0)
    glitch = (SNR_G/mf_sigma(g1, psd))*g1
    total = win + noise + glitch
    axL = axes[r,0]
    m = (TIME>T0-0.8)&(TIME<T0+0.8)
    axL.plot(TIME[m], glitch[m]*1e21, color="#D55E00", lw=0.8)
    axL.set_xlim(T0-0.8, T0+0.8)
    tag = "" if inprior else "  (outside the prior)"
    axL.set_title(f"{name}{tag}:  f0={f0:.0f} Hz, Q={Q:.0f}  →  σt={st*1000:.0f} ms, "
                  f"envelope ±3σ = {6*st:.2f} s", size=9, loc="left")
    axL.set_ylabel("strain ×1e21", size=8); axL.tick_params(labelsize=7)
    ff,tt,Sxx = spectrogram(total, fs=FS, nperseg=256, noverlap=224)
    axR = axes[r,1]
    axR.pcolormesh(tt, ff, 10*np.log10(Sxx+1e-60), shading="gouraud", cmap="viridis")
    axR.set_ylim(10, 512); axR.axvline(T_PEAK, color="w", ls=":", lw=0.8)
    axR.axvline(T0, color="r", ls="--", lw=0.8)
    axR.set_ylabel("f [Hz]", size=8); axR.tick_params(labelsize=7)
    if r==len(cases)-1:
        axL.set_xlabel("t [s]", size=8); axR.set_xlabel("t [s]", size=8)
fig.suptitle(f"Sine-Gaussian glitch width (all SNR={SNR_G:.0f}, t0={T0} s, same 36+29 M☉ event at SNR 20)\n"
             "left: glitch alone (zoom ±0.8 s), right: spectrogram of signal+noise+glitch", size=10)
fig.tight_layout()
fig.savefig(f"{S}/glitch_widths.png", dpi=130, bbox_inches="tight")
print("saved", f"{S}/glitch_widths.png")
for name,f0,Q,_ in cases:
    st = Q/(np.sqrt(2)*np.pi*f0)
    print(f"{name:22s} f0={f0:5.0f} Q={Q:4.0f}  sigma_t={st*1000:6.1f} ms  cycles in envelope ~{Q:.0f}")
