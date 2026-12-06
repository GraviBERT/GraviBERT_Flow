"""Dump the advanced-LIGO Zero-Detuned High-Power design PSD to a 2-column
(frequency, ASD) text file matching the format of ETB_PSD.txt.

The v3 noise generator (noise_data_gen_v3.py) reads a (freq, ASD) file and
squares column 1 to obtain the PSD. This script produces aLIGO_PSD.txt, the
target-domain detector curve for the cross-PSD transfer-learning experiment
(ET-B -> aLIGO).

Run once from parameter_inference/:  python -m data_tools.make_aligo_psd
"""

import numpy as np
from pycbc.psd import aLIGOZeroDetHighPower

DELTA_F = 0.25
F_LOW = 5.0
F_MAX = 2048.0  # Nyquist for the 4096 Hz sampling rate used in v3
OUT = "aLIGO_PSD.txt"

length = int(F_MAX / DELTA_F) + 1
psd = aLIGOZeroDetHighPower(length, DELTA_F, F_LOW)
freqs = np.asarray(psd.sample_frequencies)
psd_vals = np.asarray(psd)

# Keep only the band where the analytic PSD is finite and strictly positive.
mask = (psd_vals > 0) & np.isfinite(psd_vals) & (freqs >= F_LOW)
freqs = freqs[mask]
asd = np.sqrt(psd_vals[mask])

np.savetxt(OUT, np.column_stack([freqs, asd]), fmt="%.7e")
print(
    f"Wrote {OUT}: {len(freqs)} rows, "
    f"freq {freqs[0]:.2f}-{freqs[-1]:.2f} Hz, "
    f"ASD {asd.min():.3e}-{asd.max():.3e}"
)
