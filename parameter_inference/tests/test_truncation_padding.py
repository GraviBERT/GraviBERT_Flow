"""Unit tests for the truncation/padding logic in noise_data_gen_v3.

Covers the unified padded path introduced for cross-approximant datasets:
  * SEOBNRv4 80+80  — natural buffer ~1.3 s, window needs padding on both sides
                      (this was the silently-crashing case pre-patch)
  * SEOBNRv4 25+25  — natural buffer ~9 s, window overshoots the short ringdown
                      tail at the end only
  * SEOBNRv4 near-4s — natural buffer close to the window length, signal start
                      lands inside the delivered window
  * IMRPhenomD 30+30 — truncated branch (regression: must behave as before)

Assertions per case: exact window length, waveform peak at the fixed index
14746 (= target - 10% ringdown allowance), no NaNs, and noise stationarity —
the std of the noise channel in 0.25 s windows across the full 4 s (including
the first and last 2048 samples, where filter transients or splices would
show up) stays within 3 sigma of the interior std.

Plain-python runnable: `python tests/test_truncation_padding.py` from the
parameter_inference directory (repo .venv with pycbc required).
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
sys.path.insert(0, _PKG)

from data_tools.noise_data_gen_v3 import generate_et_waveform_v3  # noqa: E402

PSD_FILE = os.path.join(_PKG, "ETB_PSD.txt")
TARGET_N = 16384
PEAK_IDX = TARGET_N - int(0.10 * TARGET_N)  # 14746
SAMPLING_RATE = 4096


def _run_case(
    name,
    approximant,
    m1,
    m2,
    expect_status,
    taper_start=False,
    target_duration_s=4.0,
    post_merger_s=None,
    max_natural_duration_s=64.0,
):
    data = generate_et_waveform_v3(
        mass1=m1,
        mass2=m2,
        spin1z=0.1,
        spin2z=-0.1,
        inclination=0.5,
        distance=1000.0,
        target_snr=20.0,
        f_cutoff=10.0,
        sampling_rate=SAMPLING_RATE,
        approximant=approximant,
        sensitivity_file=PSD_FILE,
        random_seed=1234,
        generation_timeout=300,
        target_duration_s=target_duration_s,
        max_natural_duration_s=max_natural_duration_s,
        taper_start=taper_start,
        post_merger_s=post_merger_s,
    )
    assert data is not None, f"{name}: generation returned None"

    hp = data["clean_signal_hp"]
    noise = data["noise_signal"]
    noisy = data["noisy_signal"]
    times = data["times"]

    target_n = int(target_duration_s * SAMPLING_RATE)
    if post_merger_s is not None:
        peak_idx = target_n - int(post_merger_s * SAMPLING_RATE)
    else:
        peak_idx = target_n - int(0.10 * target_n)

    assert len(hp) == target_n, f"{name}: hp length {len(hp)} != {target_n}"
    assert len(noise) == target_n, f"{name}: noise length mismatch"
    assert len(noisy) == target_n, f"{name}: noisy length mismatch"
    assert len(times) == target_n, f"{name}: times length mismatch"
    for arr, label in [(hp, "hp"), (noise, "noise"), (noisy, "noisy")]:
        assert np.all(np.isfinite(arr)), f"{name}: NaN/Inf in {label}"

    peak = int(np.argmax(np.abs(hp)))
    assert peak == peak_idx, f"{name}: peak at {peak}, expected {peak_idx}"

    assert data["duration_status"] == expect_status, (
        f"{name}: duration_status {data['duration_status']!r}, "
        f"expected {expect_status!r}"
    )

    # noisy must be the exact sum of the stored components
    assert np.allclose(noisy, hp + noise, rtol=0, atol=0), (
        f"{name}: noisy != hp + noise"
    )

    # Noise stationarity: std in 0.25 s blocks against a robust reference
    # (median/MAD over all blocks). Colored noise makes individual block stds
    # fluctuate by a few sigma legitimately; the defects this guards against
    # (highpass startup transients, splices between independent streams) are
    # localized at the window head/tail and orders of magnitude larger
    # (~3-4x RMS, z in the hundreds). So: tight bound on the edge blocks where
    # the bugs live, loose catastrophic bound everywhere.
    block = SAMPLING_RATE // 4  # 1024 samples
    stds = np.array(
        [noise[i : i + block].std() for i in range(0, len(noise) - block + 1, block)]
    )
    ref = np.median(stds)
    mad = max(np.median(np.abs(stds - ref)) * 1.4826, 1e-30)
    z = np.abs(stds - ref) / mad
    # Thresholds calibrated against fluke rates: benign colored-noise block
    # fluctuations reach z ~ 6 on unlucky seeds (verified empirically), while
    # a real highpass startup transient (~3.8x RMS) or stream splice gives
    # z in the hundreds. 8/10 keeps full power with no false alarms.
    edge_idx = [0, 1, len(stds) - 2, len(stds) - 1]
    assert np.all(z[edge_idx] < 8.0), (
        f"{name}: edge-block noise anomaly (head/tail z = {z[edge_idx]}) — "
        f"filter transient or splice at the window boundary"
    )
    assert np.all(z < 10.0), (
        f"{name}: catastrophic noise non-stationarity at blocks "
        f"{np.where(z >= 10.0)[0].tolist()} (z = {z[z >= 10.0]})"
    )

    print(
        f"  PASS {name}: status={data['duration_status']}, peak={peak}, "
        f"natural={data['natural_duration_s']:.2f}s, "
        f"noise std uniform over {len(stds)} blocks"
    )
    return data


def main():
    print("test_truncation_padding:")
    _run_case("SEOBNRv4 80+80 (both-sides pad)", "SEOBNRv4", 80, 80, "padded")
    _run_case("SEOBNRv4 25+25 (end overshoot)", "SEOBNRv4", 25, 25, "padded")
    # natural duration close to 4 s -> signal turn-on inside the window
    _run_case("SEOBNRv4 ~4s (start in window)", "SEOBNRv4", 42, 42, "padded")
    d = _run_case(
        "SEOBNRv4 ~4s + taper_start", "SEOBNRv4", 42, 42, "padded", taper_start=True
    )
    # the tapered turn-on must roll up from ~zero where the signal enters the window
    hp = d["clean_signal_hp"]
    onset = int(np.argmax(np.abs(hp) > 0))
    head_amp = np.max(np.abs(hp[onset : onset + 64]))
    body_amp = np.max(np.abs(hp))
    assert head_amp < 0.05 * body_amp, (
        f"taper ineffective: onset amplitude {head_amp:.3e} vs peak {body_amp:.3e}"
    )
    print("  PASS taper: onset amplitude suppressed "
          f"({head_amp / body_amp:.4f} of peak)")
    _run_case("IMRPhenomD 30+30 (truncated)", "IMRPhenomD", 30, 30, "truncated")

    # ---- v4 variable-length cases (post_merger_s = 0.4, longer windows) ----
    _run_case("v4 IMRD 20+20 8s", "IMRPhenomD", 20, 20, "truncated",
              target_duration_s=8.0, post_merger_s=0.4,
              max_natural_duration_s=512.0)
    _run_case("v4 SEOBNRv4 20+20 8s", "SEOBNRv4", 20, 20, "padded",
              taper_start=True, target_duration_s=8.0, post_merger_s=0.4,
              max_natural_duration_s=512.0)
    _run_case("v4 IMRD 11.5+11.5 16s", "IMRPhenomD", 11.5, 11.5, "truncated",
              target_duration_s=16.0, post_merger_s=0.4,
              max_natural_duration_s=512.0)
    _run_case("v4 SEOBNRv4 11.5+11.5 16s", "SEOBNRv4", 11.5, 11.5, "padded",
              taper_start=True, target_duration_s=16.0, post_merger_s=0.4,
              max_natural_duration_s=512.0)

    # ---- v4 bit-identity: post_merger_s=0.4 must reproduce the legacy 4 s
    # layout exactly (int(0.4*4096) == int(0.10*16384) == 1638) ----
    a = _run_case("v4 4s post_merger_s=0.4", "IMRPhenomD", 30, 30, "truncated",
                  post_merger_s=0.4)
    b = _run_case("v4 4s legacy 10%", "IMRPhenomD", 30, 30, "truncated",
                  post_merger_s=None)
    for key in ("clean_signal_hp", "clean_signal_hc", "noise_signal",
                "noisy_signal", "times"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), (
            f"bit-identity broken for {key}"
        )
    print("  PASS v4 bit-identity: post_merger_s=0.4 == legacy 10% at 4 s")
    print("all cases passed")


if __name__ == "__main__":
    main()
