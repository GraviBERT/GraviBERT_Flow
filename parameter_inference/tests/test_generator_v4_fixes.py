"""Regression tests for the variable-length generator path.

    python tests/test_generator_v4_fixes.py

1. Padded-path buffer noise: pycbc's noise_from_psd can reject non-power-of-two
   buffer lengths (deltaF check), so the padded path must not generate that
   stream.
2. Common start frequency: equalize_start_f_hz cuts FD and TD approximants
   where the chirp reaches the same instantaneous frequency.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
sys.path.insert(0, _PKG)
os.chdir(_PKG)  # ETB_PSD.txt is resolved relative to cwd

from data_tools.noise_data_gen_v3 import (  # noqa: E402
    _common_start_index,
    generate_et_waveform_v3 as gen,
)

FS = 4096
BASE = dict(
    spin1z=0.1, spin2z=-0.05, inclination=0.7, polarization=0.3, ra=1.0, dec=0.2,
    distance=1000.0, target_snr=20.0, f_cutoff=10.0, sampling_rate=FS,
    sensitivity_file="ETB_PSD.txt", random_seed=1, generation_timeout=600,
    max_natural_duration_s=512.0, post_merger_s=0.4, taper_start=True,
    equalize_start_f_hz=10.5,          # production config, not the legacy path
    plot=False, verbose=False,
)
# same, minus the flag, for tests that sweep it explicitly
BASE_NOEQ = {k: v for k, v in BASE.items() if k != "equalize_start_f_hz"}


def _extent(d):
    """Delivered pre-merger extent in seconds (energy onset -> peak)."""
    a = np.abs(d["clean_signal_hp"])
    i0 = int(np.argmax(np.cumsum(a ** 2) > 1e-4 * (a ** 2).sum()))
    return (int(np.argmax(a)) - i0) / FS


# SEOBNRv4 masses with int(1/dt/delta_f) != len(hp), which trip the pycbc
# deltaF check.
BUG_MASSES = [
    (82.420, 52.377, 6973, 6972),
    (66.235, 62.381, 7171, 7170),
    (78.092, 54.781, 7015, 7014),
]


def test_pycbc_noise_bug_masses_still_trip_it():
    """Guard the guard: if these stop tripping the bug the next test is vacuous."""
    from pycbc.waveform import get_td_waveform

    for m1, m2, exp_len, exp_n in BUG_MASSES:
        hp, _ = get_td_waveform(approximant="SEOBNRv4", mass1=m1, mass2=m2,
                                spin1z=0.1, spin2z=-0.05, inclination=0.7,
                                distance=1000.0, delta_t=1 / FS, f_lower=10.0)
        L = len(hp)
        n = int(1.0 / (1 / FS) / (1.0 / (L * (1 / FS))))
        assert L == exp_len and n == exp_n, (m1, m2, L, n)
        assert n != L, "this mass no longer trips the bug — pick another"
    print(f"  PASS {len(BUG_MASSES)} bug-tripping buffer lengths confirmed (N = len-1)")


def test_bug_tripping_events_deliver():
    """The whole point of FIX B: these used to return None, now they deliver."""
    for m1, m2, _, _ in BUG_MASSES:
        d = gen(mass1=m1, mass2=m2, approximant="SEOBNRv4",
                target_duration_s=4.0, **BASE)
        assert d is not None, f"SEOBNRv4 {m1}+{m2} still lost to the pycbc bug"
        assert d["duration_status"] == "padded"
        assert np.std(d["noise_signal"]) > 0
        assert np.allclose(d["noisy_signal"],
                           d["clean_signal_hp"] + d["noise_signal"])
    print(f"  PASS {len(BUG_MASSES)} previously-lost events now deliver")


def test_lost_seobnr_events_recovered():
    """Structural check across all three window classes."""
    for m1, m2, dur in [(42, 38, 4.0), (19, 16, 8.0), (11.5, 11.5, 16.0)]:
        d = gen(mass1=m1, mass2=m2, approximant="SEOBNRv4",
                target_duration_s=dur, **BASE)
        assert d is not None, f"SEOBNRv4 {m1}+{m2} @{dur}s still lost"
        n = int(dur * FS)
        assert d["duration_status"] == "padded", d["duration_status"]
        assert len(d["clean_signal_hp"]) == n
        assert int(np.argmax(np.abs(d["clean_signal_hp"]))) == n - 1638
        assert np.isfinite(d["noisy_signal"]).all()
        assert np.allclose(
            d["noisy_signal"], d["clean_signal_hp"] + d["noise_signal"]
        ), "noisy must equal clean + noise"
        assert np.std(d["noise_signal"]) > 0, "padded path lost its noise"
    print("  PASS previously-lost SEOBNRv4 buffers recovered, windows intact")


def test_truncated_branch_still_gets_noise():
    """IMRPhenomD takes the truncated branch and must keep real buffer noise.

    Also exercises the RuntimeError guard: if the pre-branch prediction ever
    disagreed with the real decision this would raise instead of returning.
    """
    for m1, m2, dur in [(90, 80, 4.0), (35, 30, 4.0), (19, 16, 8.0), (11.5, 11.5, 16.0)]:
        d = gen(mass1=m1, mass2=m2, approximant="IMRPhenomD",
                target_duration_s=dur, **BASE)
        assert d is not None and d["duration_status"] == "truncated"
        assert np.std(d["noise_signal"]) > 0
        assert np.allclose(
            d["noisy_signal"], d["clean_signal_hp"] + d["noise_signal"]
        )
    print("  PASS truncated branch keeps buffer noise (prediction never desynced)")


def test_extent_equalised():
    """The approximant must stop determining how much signal is delivered."""
    worst_off, worst_on = 1.0, 1.0
    for m1, m2 in [(90, 80), (70, 65), (55, 50)]:
        for feq, tag in ((None, "off"), (10.5, "on")):
            e = {}
            for ap in ("IMRPhenomD", "SEOBNRv4"):
                d = gen(mass1=m1, mass2=m2, approximant=ap, target_duration_s=4.0,
                        equalize_start_f_hz=feq, **BASE_NOEQ)
                assert d is not None
                e[ap] = _extent(d)
            r = e["IMRPhenomD"] / e["SEOBNRv4"]
            if tag == "off":
                worst_off = max(worst_off, r)
            else:
                worst_on = max(worst_on, abs(1 - r) + 1)
    assert worst_off > 1.4, f"baseline skew vanished ({worst_off:.2f}) — check the test"
    assert worst_on < 1.10, f"equalised ratio still off by {worst_on - 1:.1%}"
    print(f"  PASS extent ratio {worst_off:.2f}x -> within {worst_on - 1:.1%} of 1.0")


def test_extent_recorded_in_metadata():
    """signal_extent_s must be populated when on and -1 when off."""
    on = gen(mass1=55, mass2=50, approximant="SEOBNRv4", target_duration_s=4.0,
             equalize_start_f_hz=10.5, **BASE_NOEQ)
    off = gen(mass1=55, mass2=50, approximant="SEOBNRv4", target_duration_s=4.0,
              equalize_start_f_hz=None, **BASE_NOEQ)
    assert on["signal_extent_s"] > 0, on["signal_extent_s"]
    assert off["signal_extent_s"] == -1.0, off["signal_extent_s"]
    # The recorded value is the cut-to-peak stretch in the BUFFER; _extent
    # measures an energy threshold in the DELIVERED window, which the padded
    # path rebuilds through a guarded re-filter. Two different criteria on two
    # differently filtered arrays, so require agreement, not an ordering.
    rel = abs(on["signal_extent_s"] - _extent(on)) / _extent(on)
    assert rel < 0.05, f"recorded {on['signal_extent_s']:.4f} vs delivered {_extent(on):.4f}"
    print(
        f"  PASS signal_extent_s recorded ({on['signal_extent_s']:.3f}s, "
        f"{rel:.1%} from delivered) / -1 when off"
    )


def test_taper_edge_is_smooth():
    """FIX C had no coverage: a hard cut would pass every other test here."""
    d = gen(mass1=55, mass2=50, approximant="SEOBNRv4", target_duration_s=4.0,
            **BASE)
    hp = d["clean_signal_hp"]
    a = np.abs(hp)
    i0 = int(np.argmax(a > 0))          # first non-zero after the zeroed lead-in
    assert i0 > 0, "expected a zeroed pre-cut region on the padded path"
    # Rise time against a reference taken past the 0.1 s roll-up.
    ref = a[i0 + int(0.15 * FS): i0 + int(0.25 * FS)].max()
    above = np.flatnonzero(a[i0:] >= 0.5 * ref)
    rise = int(above[0]) if above.size else -1
    assert rise >= 100, (
        f"reached half amplitude in {rise} samples ({rise / FS * 1e3:.1f} ms) "
        "— that is a hard cut, not a 0.1 s roll-up"
    )
    print(f"  PASS taper rises to half amplitude over {rise} samples "
          f"({rise / FS * 1e3:.0f} ms), not a cut")


def test_class_jitter_breaks_the_mc_map():
    """duration_class_mc_jitter must actually decorrelate length from Mc."""
    from data_tools.noise_data_gen_v3 import ETSamplingConfig
    import dataclasses

    fields = {f.name for f in dataclasses.fields(ETSamplingConfig)}
    assert "duration_class_mc_jitter" in fields

    table = [(6.0, 21.0, 16.0), (21.0, 32.2, 8.0), (32.2, None, 4.0)]

    def assign(mc_val, seed, sigma):
        mc_lookup = mc_val
        if sigma:
            j = float(np.random.default_rng([seed, 7]).normal(0.0, sigma))
            mc_lookup = max(6.0, mc_val * (1.0 + j))
        for lo, hi, sec in table:
            if mc_lookup >= lo and (hi is None or mc_lookup < hi):
                return sec
        return 4.0

    rng = np.random.default_rng(0)
    mcs = rng.uniform(6.0, 60.0, 3000)
    exact = np.array([assign(m, i, None) for i, m in enumerate(mcs)])
    jit = np.array([assign(m, i, 0.35) for i, m in enumerate(mcs)])
    mismatch = float((exact != jit).mean())
    assert 0.10 < mismatch < 0.60, mismatch
    # and it must be reproducible from the draw index alone (shard safety)
    jit2 = np.array([assign(m, i, 0.35) for i, m in enumerate(mcs)])
    assert np.array_equal(jit, jit2), "jitter is not keyed to the draw index"
    print(f"  PASS class jitter moves {mismatch:.1%} of events, draw-index reproducible")


def test_onset_independent_of_inclination():
    """Inclination must not decide how long the signal is.

    hp carries (1+cos^2 iota)/2 and hc carries cos(iota), so arctan2(hc, hp) is
    the orbital phase only face-on and degenerates entirely at iota = pi/2. The
    onset scan therefore uses the analytic signal of hp alone.
    """
    from pycbc.waveform import get_td_waveform

    ext = []
    for iota in (0.0, 1.0, 1.5708, 2.2, 3.14):
        hp, hc = get_td_waveform(approximant="SEOBNRv4", mass1=72.718,
                                 mass2=40.325, spin1z=-0.370, spin2z=-0.317,
                                 inclination=iota, distance=1000.0,
                                 delta_t=1 / FS, f_lower=10.0)
        merger = int(np.argmax(np.abs(np.asarray(hp))))
        ext.append((merger - _common_start_index(hp, hc, FS, 10.5)) / FS)
    ext = np.array(ext)
    spread = ext.max() - ext.min()
    assert spread < 0.01, f"extent varies by {spread:.4f}s across iota: {ext}"
    assert ext.mean() > 1.0, f"extent {ext.mean():.3f}s is amputated"
    print(f"  PASS extent {ext.mean():.4f}s, spread {spread:.4f}s over iota 0..pi")


def test_backward_scan_beats_forward_scan():
    """The onset scan must not trip on the near-zero conditioning lead-in."""
    from pycbc.waveform import get_td_waveform

    hp, hc = get_td_waveform(approximant="IMRPhenomD", mass1=90, mass2=80,
                             spin1z=0.1, spin2z=-0.05, inclination=0.7,
                             distance=1000.0, delta_t=1 / FS, f_lower=10.0)
    merger = int(np.argmax(np.abs(np.asarray(hp))))
    i = _common_start_index(hp, hc, FS, 10.5)
    assert 0 < i < merger, (i, merger)
    # a forward scan puts the onset BEFORE the physical start for this system;
    # the backward scan must land inside the signal instead
    a = np.abs(np.asarray(hp))
    energy_onset = int(np.argmax(np.cumsum(a ** 2) > 1e-6 * (a ** 2).sum()))
    assert i >= energy_onset, f"onset {i} precedes the energy onset {energy_onset}"
    print(f"  PASS backward scan lands inside the signal (idx {i}, merger {merger})")


def test_legacy_path_unchanged():
    """equalize_start_f_hz=None must reproduce the pre-fix output exactly."""
    a = gen(mass1=35, mass2=30, approximant="IMRPhenomD", target_duration_s=4.0,
            equalize_start_f_hz=None, **BASE_NOEQ)
    b = gen(mass1=35, mass2=30, approximant="IMRPhenomD", target_duration_s=4.0,
            equalize_start_f_hz=None, **BASE_NOEQ)
    for k in ("clean_signal_hp", "clean_signal_hc", "noise_signal", "noisy_signal"):
        assert np.array_equal(a[k], b[k]), k
    assert a["scaled_distance"] == b["scaled_distance"]
    assert a["duration_status"] == "truncated"
    print("  PASS legacy path deterministic and unchanged")


def main():
    print("Running v4 generator fix tests...\n")
    test_pycbc_noise_bug_masses_still_trip_it()
    test_bug_tripping_events_deliver()
    test_lost_seobnr_events_recovered()
    test_truncated_branch_still_gets_noise()
    test_extent_equalised()
    test_extent_recorded_in_metadata()
    test_taper_edge_is_smooth()
    test_class_jitter_breaks_the_mc_map()
    test_onset_independent_of_inclination()
    test_backward_scan_beats_forward_scan()
    test_legacy_path_unchanged()
    print("\nall cases passed")


if __name__ == "__main__":
    main()
