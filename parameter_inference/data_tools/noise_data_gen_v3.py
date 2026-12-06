"""
Gravitational Wave (GW) Data Generation Script - v3

Major changes from v2:
- Random sampling from astrophysically motivated priors (power-law masses)
- SNR distribution instead of fixed SNR
- Random inclination (uniform in cos)
- Random sky location (ra, dec) and polarization
- Both polarizations (hp, hc) stored
- Improved noise generation with proper warnings
- Consistent time handling (merger at t=0)

Key Features:
- Generate waveforms using different source parameters (masses, spins).
- Simulate noise for Einstein Telescope (using a custom PSD file).
- Scale waveforms to a randomly drawn target SNR from a configurable range.
- Includes timeouts for long-running waveform calculations.
- Random sampling from physically motivated prior distributions.
- Saves datasets in combined HDF5 and CSV format.
"""

import warnings

warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import json
import os
import time
from dataclasses import asdict, dataclass, field

# ----------------------------------------------------------#
from typing import Any, Dict, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycbc.detector import Detector
from pycbc.filter import highpass, sigma
from pycbc.filter.matchedfilter import matched_filter
from pycbc.noise import noise_from_psd
from pycbc.psd import aLIGOZeroDetHighPower
from pycbc.types import FrequencySeries, TimeSeries

# ----------------------------------------------------------#
from pycbc.waveform import get_td_waveform
from scipy import signal
from scipy.interpolate import interp1d
from tqdm import tqdm

# ============================================================
# PSD Cache (module-level)
# ============================================================
_PSD_CACHE = {}


# ============================================================
# Timeout handling
# ============================================================
# ============================================================
# Timeout handling (thread-based, safe for Colab and HDF5)
# ============================================================
class TimeoutException(Exception):
    """Custom exception for waveform generation timeouts."""

    pass


def _run_with_timeout(func, args=(), kwargs=None, timeout=120):
    """
    Run a function with a timeout using a thread.

    Unlike SIGALRM, this is safe on Colab and won't interrupt HDF5 I/O.
    The timeout only applies to the target function, not to the caller.

    Returns
    -------
    result : any
        Return value of func(*args, **kwargs)

    Raises
    ------
    TimeoutException
        If func doesn't complete within timeout seconds.
    Exception
        Any exception raised by func is re-raised.
    """
    import threading

    if kwargs is None:
        kwargs = {}

    result = [None]
    error = [None]

    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            error[0] = e

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        # Thread is still running — we can't kill it, but we can move on.
        # The thread will eventually finish in the background.
        raise TimeoutException(f"Function did not complete within {timeout}s")

    if error[0] is not None:
        raise error[0]

    return result[0]


# ============================================================
# Prior / Sampling configuration
# ============================================================
@dataclass
class ETSamplingConfig:
    """Configuration for ET dataset generation with random sampling."""

    # Number of samples to generate
    n_samples: int = 10000

    # Mass priors (solar masses) - power-law
    m1_min: float = 5.0
    m1_max: float = 100.0
    m2_min: float = 5.0
    m2_max: float = 100.0
    mass_power_law_alpha: float = 0.0  # 0 = uniform, negative = favor lower masses

    # Chirp-mass floor: skip draws with Mc below this BEFORE generation.
    # Exactly equivalent to post-hoc filtering (per-sample seeds are indexed by
    # draw position, so skipping does not shift them), but avoids paying for the
    # longest, most expensive waveforms. None disables the cut.
    mc_min: Optional[float] = None

    # Spin priors (aligned, dimensionless)
    spin_min: float = -0.4
    spin_max: float = 0.4

    # SNR range (uniform)
    snr_min: float = 5.0
    snr_max: float = 35.0

    # Inclination: sampled uniform in cos(iota) -> isotropic
    # Polarization: uniform [0, 2*pi]
    # RA: uniform [0, 2*pi]
    # Dec: uniform in sin(dec) -> isotropic on sphere

    # Waveform settings
    f_cutoff: float = 10.0
    sampling_rate: int = 4096
    approximant: str = "IMRPhenomD"
    sensitivity_file: str = "ETB_PSD.txt"
    initial_distance_mpc: float = 1000.0
    generation_timeout: int = 120  # IMRPhenomD is fast, shorter timeout is fine

    # Duration control:
    # target_duration_s: All output waveforms will be exactly this length (seconds).
    #   - Shorter waveforms are zero-padded at the beginning (pre-merger silence)
    #   - Longer waveforms are truncated from the beginning (keeping the merger)
    # max_natural_duration_s: Skip waveforms whose natural duration exceeds this.
    #   Prevents extremely long waveform generation for low-mass systems.
    #   Set to None to disable (will rely on generation_timeout instead).
    target_duration_s: float = 4.0
    max_natural_duration_s: Optional[float] = 64.0

    # v4 variable-length mode (all None => legacy fixed-length behaviour):
    # duration_classes: list of [mc_lo, mc_hi, seconds] rows. The event's
    #   pre-draw chirp mass selects the row (mc_lo <= Mc < mc_hi; mc_hi may be
    #   null = unbounded) and its window length. Events whose natural duration
    #   comes out shorter than the window fall into the existing padded path
    #   (peak-aligned), so boundary cases are graceful.
    # post_merger_s: absolute post-merger tail in SECONDS for every class
    #   (None => legacy 10% of the window). 0.4 s reproduces the v3 4 s layout
    #   bit-exactly: int(0.4*4096) == int(0.10*16384) == 1638.
    # approximant_mix: dict {approximant: probability}; the per-event choice is
    #   drawn from np.random.default_rng(sample_seed) so it depends only on the
    #   draw index (seed-safe under skips). None => config.approximant for all.
    #   With a mix, taper_start applies only to non-IMRPhenomD events (native
    #   time-domain turn-on); without a mix, legacy behaviour is kept.
    duration_classes: Optional[list] = None
    post_merger_s: Optional[float] = None
    approximant_mix: Optional[dict] = None

    # Sharded generation across independent cluster jobs. Set n_total_draws to
    # the GLOBAL draw count (same in every job) and give each job its own
    # [draw_offset, draw_offset + n_samples) slice. Parameter draws, per-event
    # seeds, duration classes and approximant choices are all keyed by the
    # GLOBAL draw index, so the union of the shards is byte-identical to one
    # big run. Batch files / waveform ids are offset by draw_offset => globally
    # unique; each job must still write to its OWN output_dir (metadata.csv is
    # per-job) and the h5 files + CSVs are merged afterwards.
    n_total_draws: Optional[int] = None
    draw_offset: int = 0

    # Taper the start of the raw waveform before SNR computation. Native
    # time-domain approximants (e.g. SEOBNRv4) switch on abruptly at f_lower;
    # when the signal start falls inside the delivered window (natural duration
    # close to target_duration_s) the un-tapered turn-on rings after the
    # highpass. Off by default so IMRPhenomD datasets are bit-reproducible.
    taper_start: bool = False

    # Cut every waveform at the sample where its instantaneous frequency first
    # reaches this value, and taper the new edge. None disables (legacy).
    # pycbc starts FD approximants (IMRPhenomD) below f_lower with a ramp, while
    # TD approximants (SEOBNRv4) start at f_lower; a common start frequency
    # gives both the same signal extent.
    equalize_start_f_hz: Optional[float] = None

    # Relative Gaussian jitter applied to the chirp mass used for the
    # duration-class LOOKUP ONLY -- never to the mc_min gate, never to a label.
    # None disables (legacy exact lookup). Decorrelates the window length from
    # the chirp mass (with an exact lookup, x.shape alone leaks Mc).
    duration_class_mc_jitter: Optional[float] = None

    # Per-event Gaussian jitter (sigma, in seconds) of the merger position
    # inside the window, applied by shifting post_merger_s per event. Drawn from
    # np.random.default_rng([sample_seed, 11]), so datasets at different sigmas
    # share the same events. Clamped to keep the peak >= 0.5 s after the window
    # start and >= 0.05 s before its end. Requires an explicit post_merger_s;
    # realised offsets are stored as `merger_offset_s`. None disables.
    merger_offset_jitter_s: Optional[float] = None

    # Output
    output_dir: str = "et_dataset_v3"
    random_seed: int = 42
    batch_size: int = 5000

    def save_json(self, path: str):
        """Save configuration to JSON."""
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "ETSamplingConfig":
        """Load configuration from JSON."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


def sample_parameters(config: ETSamplingConfig, rng: np.random.Generator) -> list[dict]:
    """
    Sample n_samples parameter sets from astrophysically motivated priors.

    Prior distributions:
    - m1: power-law p(m1) ~ m1^alpha, in [m1_min, m1_max]
    - m2: uniform in [m2_min, m1] (enforcing m2 <= m1)
    - spin1z, spin2z: uniform in [spin_min, spin_max]
    - inclination: uniform in cos(iota), i.e. iota = arccos(U(-1,1))
    - polarization: uniform in [0, 2*pi]
    - ra: uniform in [0, 2*pi]
    - dec: arcsin(U(-1,1)) for isotropic on sphere
    - target_snr: uniform in [snr_min, snr_max]

    Parameters
    ----------
    config : ETSamplingConfig
        Configuration with prior bounds.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    list[dict]
        List of parameter dictionaries, one per sample.
    """
    n = config.n_samples
    alpha = config.mass_power_law_alpha

    # --- Mass 1: power-law sampling via inverse CDF ---
    # p(m1) ~ m1^alpha
    # alpha=0 => uniform, alpha=-1 => log-uniform, other => power-law
    a1 = alpha + 1.0
    if abs(alpha) < 1e-10:
        # Uniform distribution
        m1_samples = rng.uniform(config.m1_min, config.m1_max, size=n)
    elif abs(a1) < 1e-10:
        # Special case: alpha = -1 => p(m) ~ 1/m => log-uniform
        log_m1_min = np.log(config.m1_min)
        log_m1_max = np.log(config.m1_max)
        m1_samples = np.exp(rng.uniform(log_m1_min, log_m1_max, size=n))
    else:
        u = rng.uniform(0, 1, size=n)
        m1_min_a1 = config.m1_min**a1
        m1_max_a1 = config.m1_max**a1
        m1_samples = (u * (m1_max_a1 - m1_min_a1) + m1_min_a1) ** (1.0 / a1)

    # --- Mass 2: uniform in [m2_min, m1] (enforcing m2 <= m1) ---
    m2_samples = np.array(
        [
            rng.uniform(config.m2_min, m1) if m1 > config.m2_min else config.m2_min
            for m1 in m1_samples
        ]
    )

    # --- Spins: uniform ---
    spin1z_samples = rng.uniform(config.spin_min, config.spin_max, size=n)
    spin2z_samples = rng.uniform(config.spin_min, config.spin_max, size=n)

    # --- Inclination: isotropic => iota = arccos(U(-1,1)) ---
    cos_iota = rng.uniform(-1, 1, size=n)
    inclination_samples = np.arccos(cos_iota)

    # --- Polarization: uniform [0, 2*pi] ---
    polarization_samples = rng.uniform(0, 2 * np.pi, size=n)

    # --- Sky location: isotropic on sphere ---
    ra_samples = rng.uniform(0, 2 * np.pi, size=n)
    sin_dec = rng.uniform(-1, 1, size=n)
    dec_samples = np.arcsin(sin_dec)

    # --- SNR: uniform in [snr_min, snr_max] ---
    snr_samples = rng.uniform(config.snr_min, config.snr_max, size=n)

    # Build parameter list
    params_list = []
    for i in range(n):
        m1 = float(m1_samples[i])
        m2 = float(m2_samples[i])
        mtotal = m1 + m2
        q = m1 / m2 if m2 > 0 else 0
        chi_eff = (
            (m1 * spin1z_samples[i] + m2 * spin2z_samples[i]) / mtotal
            if mtotal > 0
            else 0
        )

        params_list.append(
            {
                "mass1": m1,
                "mass2": m2,
                "mtotal": mtotal,
                "q": q,
                "spin1z": float(spin1z_samples[i]),
                "spin2z": float(spin2z_samples[i]),
                "chi_eff": float(chi_eff),
                "inclination": float(inclination_samples[i]),
                "polarization": float(polarization_samples[i]),
                "ra": float(ra_samples[i]),
                "dec": float(dec_samples[i]),
                "target_snr": float(snr_samples[i]),
            }
        )

    return params_list


# ============================================================
# ET Waveform Generator (v3 - with inclination & both polarizations)
# ============================================================
def _common_start_index(hp, hc, sampling_rate, f_ref, stride=32):
    """First sample at which the chirp has reached ``f_ref``, scanned BACKWARD.

    The instantaneous frequency comes from the unwrapped phase of the ANALYTIC
    SIGNAL of hp (Hilbert transform), differenced over ``stride`` samples to
    kill sample-to-sample jitter. The scan starts at the amplitude peak and
    walks back to the first sample below ``f_ref``: the chirp is monotone over
    that stretch, so the walk never reaches the numerically meaningless phase of
    the near-zero conditioning lead-in that a forward scan trips over (measured:
    a forward scan puts the IMRPhenomD onset 3.5 s before the merger for a
    system whose entire signal is 1.8 s long).

    hc is accepted for signature stability but deliberately NOT used. The
    obvious `arctan2(hc, hp)` is the orbital phase only for circular
    polarisation: hp carries (1+cos^2 iota)/2 and hc carries cos(iota), so the
    pair traces an ellipse whose eccentricity grows toward edge-on, and at
    iota = pi/2 hc vanishes entirely and the "phase" degenerates into a square
    wave. Measured on m1=72.7 m2=40.3: the recovered extent collapses from
    1.565 s face-on to 0.065 s edge-on, a 24x amputation, and since inclination
    is sampled isotropically that hits roughly half the catalogue. The analytic
    signal of hp alone has no such dependence (measured constant to 1e-3 s
    across iota = 0 .. pi).

    Returns 0 when the whole buffer is already above f_ref.
    """
    a = np.asarray(hp)
    merger_idx = int(np.argmax(np.abs(a)))
    if merger_idx <= 2 * stride:
        return 0

    # Transform on a fast FFT length; SEOBNRv4 buffers are arbitrary integers
    # and a bad factorisation makes scipy's hilbert crawl.
    from scipy.fft import next_fast_len

    n_fft = next_fast_len(len(a))
    phase = np.unwrap(np.angle(signal.hilbert(a, N=n_fft)[: len(a)]))

    freq = np.empty_like(phase)
    freq[stride:-stride] = (
        (phase[2 * stride :] - phase[: -2 * stride])
        * sampling_rate
        / (2 * stride * 2 * np.pi)
    )
    freq[:stride] = freq[stride]
    freq[-stride:] = freq[-stride - 1]

    # Stop `stride` samples short of the peak: the centred difference reaches
    # `stride` samples PAST its index, so within that margin the window straddles
    # the merger and np.abs() can turn an aliased estimate into a spurious
    # "below f_ref".
    below = np.flatnonzero(np.abs(freq[: max(0, merger_idx - stride)]) < f_ref)
    return int(below[-1]) if below.size else 0


def generate_et_waveform_v3(
    mass1=150.0,
    mass2=100.0,
    spin1z=0.0,
    spin2z=0.0,
    inclination=0.0,
    polarization=0.0,
    ra=0.0,
    dec=0.0,
    distance=1000.0,
    target_snr=20.0,
    f_cutoff=5.0,
    sampling_rate=4096,
    approximant="SEOBNRv4",
    sensitivity_file="ETB_PSD.txt",
    random_seed=42,
    generation_timeout=120,
    target_duration_s=None,
    max_natural_duration_s=None,
    delta_f=None,
    taper_start=False,
    post_merger_s=None,
    equalize_start_f_hz=None,
    plot=False,
    verbose=False,
):
    """
    Generate a gravitational waveform with Einstein Telescope noise.

    Improvements over v2:
    - Accepts inclination as parameter (not hardcoded to face-on)
    - Accepts sky location (ra, dec) and polarization
    - Returns both hp and hc polarizations
    - Applies highpass to both signal and noise consistently
    - No white-noise fallback (skips with proper error diagnostics)
    - Consistent time handling with merger at t=0
    - Fixed output duration via truncation/padding

    Duration handling:
    - The natural waveform length depends on masses and f_cutoff. Low masses at
      low f_cutoff can produce waveforms lasting hundreds of seconds.
    - max_natural_duration_s: If the natural waveform exceeds this, skip it. This
      prevents memory issues before they occur.
    - target_duration_s: If set, the output arrays (signal, noise, noisy) are
      truncated or zero-padded to exactly this length. The merger (end of waveform)
      is always aligned to the end of the array, so truncation removes early inspiral
      and padding adds silence before the signal starts. This ensures all outputs
      have identical length for direct use in ML training.

    Parameters
    ----------
    mass1, mass2 : float
        Component masses in solar masses.
    spin1z, spin2z : float
        Aligned spin components (dimensionless).
    inclination : float
        Inclination angle in radians.
    polarization : float
        Polarization angle in radians.
    ra, dec : float
        Right ascension and declination in radians.
    distance : float
        Initial luminosity distance in Mpc (will be rescaled for target SNR).
    target_snr : float
        Desired network SNR.
    f_cutoff : float
        Lower frequency cutoff in Hz.
    sampling_rate : int
        Sampling rate in Hz.
    approximant : str
        Waveform approximant name.
    sensitivity_file : str
        Path to ET PSD/ASD text file (two columns: freq, ASD).
    random_seed : int
        Seed for noise generation.
    generation_timeout : int
        Timeout in seconds for waveform generation.
    target_duration_s : float, optional
        If set, output arrays will be exactly this many seconds long.
        Shorter waveforms are zero-padded at the start, longer ones truncated.
    max_natural_duration_s : float, optional
        If set, skip waveforms whose natural duration exceeds this value (seconds).
    delta_f : float, optional
        If set, use this frequency resolution instead of natural one.
    plot : bool
        Whether to generate diagnostic plots.
    verbose : bool
        Whether to print diagnostic info.

    Returns
    -------
    dict or None
        Dictionary with waveform data, or None if generation failed/timed out/skipped.
        Includes 'skip_reason' key in the dict if verbose, for diagnostics.
    """
    delta_t = 1.0 / sampling_rate

    # --- Generate waveform with timeout ---
    wf_params = {
        "approximant": approximant,
        "mass1": mass1,
        "mass2": mass2,
        "spin1z": spin1z,
        "spin2z": spin2z,
        "inclination": inclination,
        "distance": distance,
        "delta_t": delta_t,
        "f_lower": f_cutoff,
    }

    try:
        hp, hc = _run_with_timeout(
            get_td_waveform, kwargs=wf_params, timeout=generation_timeout
        )
    except TimeoutException:
        tqdm.write(
            f"TIMEOUT: m1={mass1:.1f}, m2={mass2:.1f} exceeded {generation_timeout}s. Skipping."
        )
        return None
    except Exception as e:
        tqdm.write(f"ERROR generating waveform: m1={mass1:.1f}, m2={mass2:.1f}. {e}")
        return None

    # --- Check natural duration ---
    natural_duration_s = len(hp) * delta_t
    if (
        max_natural_duration_s is not None
        and natural_duration_s > max_natural_duration_s
    ):
        tqdm.write(
            f"SKIP: m1={mass1:.1f}, m2={mass2:.1f} natural duration "
            f"{natural_duration_s:.1f}s > max {max_natural_duration_s:.1f}s"
        )
        return None

    # --- Common start across approximants (v4) -----------------------------
    # Cut both polarisations where the chirp first reaches equalize_start_f_hz
    # and roll up over 0.1 s from there. Applied BEFORE the SNR computation so
    # target_snr (and hence the distance label) refers to the delivered signal.
    # Supersedes taper_start: td_taper already zeroes everything before the cut,
    # so this both equalises the extent and tapers the edge, for EVERY
    # approximant. See ETSamplingConfig.equalize_start_f_hz.
    signal_extent_s = None
    if equalize_start_f_hz is not None:
        from pycbc.waveform.utils import td_taper

        cut_idx = _common_start_index(hp, hc, sampling_rate, equalize_start_f_hz)
        merger_idx0 = int(np.argmax(np.abs(np.asarray(hp))))
        signal_extent_s = (merger_idx0 - cut_idx) / sampling_rate
        if cut_idx > 0:
            t0 = float(hp.start_time) + cut_idx / sampling_rate
            hp = td_taper(hp, t0, t0 + 0.1, side="left")
            hc = td_taper(hc, t0, t0 + 0.1, side="left")
    elif taper_start:
        # --- Legacy start taper (native-TD approximants with abrupt turn-on) ---
        # Half-Kaiser roll-up over the first 0.1 s of the BUFFER. Note this is a
        # no-op for IMRPhenomD, whose buffer head is LAL conditioning content at
        # ~5e-6 of peak, ~10 s before the physical onset: measured SNR change is
        # 1e-11. Kept only for bit-reproducibility of pre-v4 datasets.
        from pycbc.waveform.utils import td_taper

        taper_t0 = float(hp.start_time)
        hp = td_taper(hp, taper_t0, taper_t0 + 0.1, side="left")
        hc = td_taper(hc, taper_t0, taper_t0 + 0.1, side="left")

    waveform_epoch = hp.start_time

    # --- Load and interpolate PSD ---
    cache_key = f"et_{sensitivity_file}_{sampling_rate}"
    if cache_key in _PSD_CACHE:
        frequencies, psd_values = _PSD_CACHE[cache_key]
    else:
        data = np.loadtxt(sensitivity_file)
        frequencies = data[:, 0]
        asd_values = data[:, 1]
        psd_values = asd_values**2  # ASD -> PSD
        _PSD_CACHE[cache_key] = (frequencies, psd_values)

    # Determine frequency resolution
    hp_freq = hp.to_frequencyseries()
    waveform_delta_f = delta_f if delta_f is not None else hp_freq.delta_f

    # Interpolate the PSD in log-log space onto a uniform grid at a given
    # delta_f. Used for the natural-buffer PSD (SNR + main noise stream) and,
    # in the padded path, for a second PSD matching the pad-noise length.
    log_freq = np.log10(frequencies)
    log_psd = np.log10(psd_values)
    psd_interp = interp1d(
        log_freq,
        log_psd,
        bounds_error=False,
        fill_value=(log_psd[0], log_psd[-1]),
        kind="linear",
    )

    def _interp_psd(target_delta_f):
        freqs = np.arange(0, sampling_rate / 2 + target_delta_f, target_delta_f)
        uniform_psd = np.zeros(len(freqs))
        valid_indices = (
            (freqs > 0)
            & (freqs >= np.min(frequencies))
            & (freqs <= np.max(frequencies))
        )
        uniform_psd[valid_indices] = 10 ** psd_interp(np.log10(freqs[valid_indices]))
        uniform_psd[freqs <= 0] = 0
        uniform_psd[0] = uniform_psd[1] if len(uniform_psd) > 1 else 1e-48

        # Ensure no zeros in PSD (use minimum from original data)
        psd_mask = psd_values > 0
        if np.any(psd_mask):
            min_psd_value = np.min(psd_values[psd_mask])
            uniform_psd = np.maximum(uniform_psd, min_psd_value * 1e-6)

        return FrequencySeries(uniform_psd, delta_f=target_delta_f)

    psd = _interp_psd(waveform_delta_f)

    # --- Calculate SNR and scale to target ---
    try:
        snr_hp = sigma(hp, psd=psd, low_frequency_cutoff=f_cutoff)
    except ValueError as e:
        if verbose:
            print(f"  sigma() failed ({e}), using matched_filter fallback")
        matched_snr = matched_filter(hp, hp, psd=psd, low_frequency_cutoff=f_cutoff)
        snr_hp = abs(matched_snr).max()

    if snr_hp <= 0:
        tqdm.write(f"WARNING: SNR=0 for m1={mass1:.1f}, m2={mass2:.1f}. Skipping.")
        return None

    scale_factor = target_snr / snr_hp
    scaled_hp = hp * scale_factor
    scaled_hc = hc * scale_factor
    scaled_distance = distance / scale_factor

    # --- Generate colored Gaussian noise ---
    # We generate noise at the FULL natural waveform length first (matching hp),
    # then truncate/pad together with the signal below.
    psd_array = psd.numpy()
    min_psd_floor = 1e-60
    psd_had_issues = False
    if np.any(psd_array <= 0) or np.any(~np.isfinite(psd_array)):
        psd_had_issues = True
        n_bad = np.sum(psd_array <= 0) + np.sum(~np.isfinite(psd_array))
        psd_array = np.maximum(psd_array, min_psd_floor)
        psd_array = np.nan_to_num(
            psd_array, nan=min_psd_floor, posinf=1e20, neginf=min_psd_floor
        )
        psd = FrequencySeries(psd_array, delta_f=psd.delta_f)
        if verbose:
            print(
                f"  WARNING: PSD had {n_bad} invalid values (fixed with floor={min_psd_floor})"
            )

    # Skip the natural-buffer noise when the window will be built on the padded
    # path (it generates its own stream). pycbc's noise_from_psd truncates
    # 1/(delta_t*delta_f) while delta_f is rounded, so non-power-of-two buffers
    # can fail XLALSimNoise's deltaF check.
    needs_buffer_noise = True
    if target_duration_s is not None:
        _target_n = int(target_duration_s * sampling_rate)
        _post = (
            int(post_merger_s * sampling_rate)
            if post_merger_s is not None
            else int(0.10 * _target_n)
        )
        _end = int(np.argmax(np.abs(np.asarray(scaled_hp)))) + _post
        needs_buffer_noise = (_end - _target_n) >= 0 and _end <= len(hp)

    if not needs_buffer_noise:
        # None, not zeros: if the prediction ever disagreed with the real branch
        # the truncated path would raise instead of shipping silent silence.
        noise = None
    else:
        try:
            noise = noise_from_psd(len(hp), delta_t, psd, seed=random_seed)
        except Exception as e:
            # Detailed diagnostics for noise failure
            tqdm.write(
                f"NOISE FAILED: m1={mass1:.1f}, m2={mass2:.1f}, "
                f"len(hp)={len(hp)}, delta_t={delta_t}, "
                f"psd_len={len(psd)}, psd_delta_f={psd.delta_f:.6f}, "
                f"psd_had_issues={psd_had_issues}, "
                f"natural_duration={natural_duration_s:.1f}s. "
                f"Error: {e}"
            )
            return None

    if noise is not None:
        noise._epoch = waveform_epoch

    # --- Highpass filter both signal and noise consistently ---
    # Keep pre-filter references: the padded path re-filters the signal with a
    # zero guard on both sides so the filter's edge transients (which sit at
    # the buffer boundaries and would otherwise land INSIDE short-waveform
    # windows) stay outside the delivered data.
    scaled_hp_prefilter = scaled_hp
    scaled_hc_prefilter = scaled_hc
    if f_cutoff > 0:
        if noise is not None:
            noise = highpass(noise, f_cutoff)
        scaled_hp = highpass(scaled_hp, f_cutoff)
        scaled_hc = highpass(scaled_hc, f_cutoff)

    # --- Convert to numpy for truncation/padding ---
    hp_array = np.array(scaled_hp)
    hc_array = np.array(scaled_hc)
    if noise is not None:
        noise_array = np.array(noise)
        noisy_array = np.array(scaled_hp + noise)
    else:
        noise_array = noisy_array = None

    # --- Time array: merger aligned to end ---
    # Natural time: merger is at t=0, inspiral at t<0
    start_time_s = float(waveform_epoch)
    times_natural = np.arange(len(hp)) * delta_t + start_time_s

    # --- Truncation / Padding to target duration ---
    # Strategy: find the merger (peak amplitude), then take a window that places
    # the merger near the end (at ~90% of the window), preserving some ringdown.
    # This handles IMRPhenomD which may have significant zero-padding after ringdown.
    duration_status = "natural"
    if target_duration_s is not None:
        target_n_samples = int(target_duration_s * sampling_rate)
        n_natural = len(hp_array)

        # Find merger position (peak of |hp|)
        merger_idx = np.argmax(np.abs(hp_array))

        # Post-merger tail: absolute seconds when post_merger_s is given
        # (variable-length mode keeps the SAME tail for every window length),
        # legacy 10% of the window otherwise. For the 4 s window the two are
        # identical: int(0.4*4096) == int(0.10*16384) == 1638.
        if post_merger_s is not None:
            post_merger_samples = int(post_merger_s * sampling_rate)
        else:
            post_merger_samples = int(0.10 * target_n_samples)

        # Calculate the window: [start_idx, end_idx)
        # No clamp to n_natural: if the natural buffer ends less than
        # post_merger_samples after the peak (native-TD approximants with short
        # ringdown tails), the sample is routed to the padded path below so the
        # peak still lands at the same fixed window position for every
        # approximant.
        end_idx = merger_idx + post_merger_samples
        start_idx = end_idx - target_n_samples

        if start_idx >= 0 and end_idx <= n_natural:
            # Window fits entirely within the natural waveform — just slice
            duration_status = "truncated"
            if noise_array is None:
                # The pre-branch prediction above said "padded" and skipped the
                # buffer noise, but the real decision came out "truncated".
                # Fail loudly rather than ship a window with no noise in it.
                raise RuntimeError(
                    f"buffer noise was skipped but the truncated branch was "
                    f"taken (m1={mass1:.1f}, m2={mass2:.1f}, "
                    f"merger_idx={merger_idx}, n_natural={n_natural}) — the "
                    f"needs_buffer_noise prediction is out of sync"
                )
            hp_array = hp_array[start_idx:end_idx]
            hc_array = hc_array[start_idx:end_idx]
            noise_array = noise_array[start_idx:end_idx]
            noisy_array = noisy_array[start_idx:end_idx]
            times = times_natural[start_idx:end_idx]
        else:
            # Unified padded path: the window does not fit inside the natural
            # buffer (short waveform, and/or a ringdown tail shorter than
            # post_merger_samples). Build the window from scratch:
            #   * signal: zeros with the available hp/hc content copied in so
            #     the peak lands at the same fixed index as the truncated
            #     branch (target_n_samples - post_merger_samples);
            #   * noise: ONE continuous colored stream, highpassed, interior
            #     slice. No splices between independent streams and no filter
            #     edge transients inside the window — statistically identical
            #     to the interior slices the truncated branch delivers.
            duration_status = "padded"

            peak_target = target_n_samples - post_merger_samples
            offset = peak_target - merger_idx
            win_start = max(0, offset)
            win_end = min(target_n_samples, offset + n_natural)
            src_start = win_start - offset
            src_end = win_end - offset

            # Re-filter the signal with a 1 s zero guard on each side: the
            # buffer head (and, for a zero-phase filter, the tail) carries the
            # highpass edge transient, and for short waveforms those buffer
            # boundaries fall INSIDE the delivered window. With the guard the
            # transient lives in the zeros and the in-window response is the
            # steady-state filter output, matching what interior slices get.
            if f_cutoff > 0:
                guard_n = sampling_rate
                z = np.zeros(guard_n)
                hp_g = TimeSeries(
                    np.concatenate([z, np.asarray(scaled_hp_prefilter), z]),
                    delta_t=delta_t,
                )
                hc_g = TimeSeries(
                    np.concatenate([z, np.asarray(scaled_hc_prefilter), z]),
                    delta_t=delta_t,
                )
                hp_buf = np.array(highpass(hp_g, f_cutoff))[guard_n:-guard_n]
                hc_buf = np.array(highpass(hc_g, f_cutoff))[guard_n:-guard_n]
            else:
                hp_buf = np.asarray(scaled_hp_prefilter)
                hc_buf = np.asarray(scaled_hc_prefilter)

            hp_win = np.zeros(target_n_samples)
            hc_win = np.zeros(target_n_samples)
            hp_win[win_start:win_end] = hp_buf[src_start:src_end]
            hc_win[win_start:win_end] = hc_buf[src_start:src_end]

            # Continuous noise stream with a 1 s guard on each side; the
            # interior slice excludes the highpass edge transients entirely.
            guard = sampling_rate
            noise_len = target_n_samples + 2 * guard
            pad_psd = _interp_psd(1.0 / (noise_len * delta_t))
            try:
                pad_noise = noise_from_psd(
                    noise_len, delta_t, pad_psd, seed=random_seed + 1_000_000
                )
            except Exception as e:
                tqdm.write(
                    f"PAD NOISE FAILED: m1={mass1:.1f}, m2={mass2:.1f}, "
                    f"noise_len={noise_len}. Error: {e}"
                )
                return None
            if f_cutoff > 0:
                pad_noise = highpass(pad_noise, f_cutoff)
            noise_win = np.array(pad_noise)[guard : guard + target_n_samples]

            hp_array = hp_win
            hc_array = hc_win
            noise_array = noise_win
            noisy_array = hp_win + noise_win

            # Time axis anchored so the peak keeps its natural-time stamp
            t_merger = times_natural[merger_idx]
            times = (np.arange(target_n_samples) - peak_target) * delta_t + t_merger

        # Safety check: ensure exact target length
        assert len(hp_array) == target_n_samples, (
            f"Length mismatch: got {len(hp_array)}, expected {target_n_samples}"
        )
    else:
        times = times_natural

    # --- Verbose diagnostics ---
    if verbose:
        print(f"  Natural: {len(hp)} samples ({natural_duration_s:.2f}s)")
        if target_duration_s is not None:
            print(
                f"  Output:  {len(hp_array)} samples ({target_duration_s:.2f}s) "
                f"[{'truncated' if natural_duration_s > target_duration_s else 'padded'}]"
            )
        print(
            f"  delta_f: waveform={waveform_delta_f:.6f} Hz, PSD={psd.delta_f:.6f} Hz"
        )
        print(f"  SNR(hp): original={snr_hp:.2f}, target={target_snr:.2f}")
        print(
            f"  Scale factor: {scale_factor:.4f}, Distance: {scaled_distance:.2f} Mpc"
        )
        print(f"  Inclination: {np.degrees(inclination):.1f}°")

    # --- Diagnostic plots ---
    if plot:
        _plot_et_waveform(
            times,
            hp_array,
            noise_array,
            noisy_array,
            mass1,
            mass2,
            distance,
            target_snr,
            delta_t,
            sampling_rate,
            frequencies,
            np.sqrt(psd_values),
        )

    return {
        "clean_signal_hp": hp_array,
        "clean_signal_hc": hc_array,
        "noise_signal": noise_array,
        "noisy_signal": noisy_array,
        "times": times,
        "scaled_distance": scaled_distance,
        "snr": target_snr,
        "epoch": waveform_epoch,
        "natural_duration_s": natural_duration_s,
        "duration_status": duration_status,
        "signal_extent_s": (
            -1.0 if signal_extent_s is None else float(signal_extent_s)
        ),
        "inclination": inclination,
        "polarization": polarization,
        "ra": ra,
        "dec": dec,
    }


def _plot_et_waveform(
    times,
    signal_array,
    noise_array,
    noisy_array,
    mass1,
    mass2,
    distance,
    target_snr,
    delta_t,
    sampling_rate,
    frequencies,
    asd_values,
):
    """Generate diagnostic plots for ET waveform."""
    os.makedirs("et_output_v3", exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(times, signal_array)
    axes[0].set_title(
        f"Clean Signal (m1={mass1:.1f}M☉, m2={mass2:.1f}M☉, d={distance:.0f}Mpc)"
    )
    axes[0].set_ylabel("Strain")
    axes[0].grid(True)

    noise_amp = np.max(np.abs(noise_array))
    axes[1].plot(times, noise_array)
    axes[1].set_title(f"ET Noise (max={noise_amp:.2e})")
    axes[1].set_ylabel("Strain")
    axes[1].grid(True)

    axes[2].plot(times, noisy_array)
    axes[2].set_title(f"Noisy Signal (SNR={target_snr:.1f})")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Strain")
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("et_output_v3/et_waveform_full.png", dpi=150)
    plt.close(fig)


# ============================================================
# Batch saving (v3 - includes new extrinsic parameters + hc)
# ============================================================

# All metadata columns stored in CSV and HDF5 attributes
_METADATA_COLUMNS = [
    "mass1",
    "mass2",
    "mtotal",
    "q",
    "spin1z",
    "spin2z",
    "chi_eff",
    "inclination",
    "polarization",
    "ra",
    "dec",
    "final_distance_for_snr",
    "target_snr",
    "natural_duration_s",
    "duration_status",
    "signal_extent_s",
    "approximant",
    "target_duration_s",
    "merger_offset_s",
]


def _save_batch_v3(batch_results, metadata_file, h5_dir, offset):
    """
    Save a batch of waveforms to disk.

    Each batch is written to its own HDF5 file (no append mode).
    This eliminates HDF5 corruption from repeated open/close cycles.

    File naming: waveforms_batch_000000.h5, waveforms_batch_000100.h5, ...
    where the number is the offset (first waveform index in the batch).

    A simple merge script or lazy-loading dataloader can combine them.
    """
    if len(batch_results["mass1"]) == 0:
        return

    # --- CSV: append metadata ---
    metadata_dict = {col: batch_results[col] for col in _METADATA_COLUMNS}
    batch_df = pd.DataFrame(metadata_dict)
    batch_df.index += offset
    batch_df.to_csv(metadata_file, mode="a", header=False, index_label="waveform_id")

    # --- HDF5: one file per batch (write mode, no append) ---
    h5_path = os.path.join(h5_dir, f"waveforms_batch_{offset:06d}.h5")

    try:
        with h5py.File(h5_path, "w") as f:
            _write_waveforms_to_h5(f, batch_results, offset)
    except Exception as e:
        tqdm.write(f"ERROR writing {h5_path}: {e}")
        _emergency_save_numpy(batch_results, h5_dir, offset)


def _write_waveforms_to_h5(f, batch_results, offset):
    """Write a batch of waveforms into an open HDF5 file handle.

    Uses float32 to halve storage and gzip compression for further savings.
    For ML training, float32 precision is more than sufficient.
    """
    # Mapping: HDF5 dataset name -> batch_results key
    _TIMESERIES_KEYS = {
        "times": "times",
        "clean_signal_hp": "clean_signal_hp",
        "clean_signal_hc": "clean_signal_hc",
        "noise_signal": "noise_signal",
        "noisy_signal_hp": "noisy_signal",
    }

    for i in range(len(batch_results["mass1"])):
        waveform_idx = offset + i
        grp_name = f"waveform_{waveform_idx:06d}"
        grp = f.create_group(grp_name)

        # Time-series data (float32 + gzip compression)
        for h5_name, batch_key in _TIMESERIES_KEYS.items():
            arr = np.asarray(batch_results[batch_key][i], dtype=np.float32)
            grp.create_dataset(
                h5_name, data=arr, compression="gzip", compression_opts=1
            )

        # Metadata as attributes
        for col in _METADATA_COLUMNS:
            grp.attrs[col] = batch_results[col][i]


def _emergency_save_numpy(batch_results, output_dir, offset):
    """Last-resort save when HDF5 completely fails — dump as .npz files."""
    emergency_dir = os.path.join(output_dir, "emergency_batches")
    os.makedirs(emergency_dir, exist_ok=True)

    save_path = os.path.join(emergency_dir, f"batch_offset_{offset}.npz")
    save_dict = {}
    for key in batch_results:
        try:
            save_dict[key] = np.array(batch_results[key])
        except Exception:
            save_dict[key] = np.array(batch_results[key], dtype=object)

    np.savez(save_path, **save_dict)
    tqdm.write(f"EMERGENCY: Saved batch as numpy: {save_path}")


# ============================================================
# Main dataset generation (v3 - random sampling)
# ============================================================
def generate_et_dataset_v3(config: ETSamplingConfig):
    """
    Generate an ET gravitational wave dataset with random sampling from
    astrophysically motivated priors.

    Parameters
    ----------
    config : ETSamplingConfig
        Full configuration for the generation run.

    Returns
    -------
    dict
        Summary with total_generated and total_saved counts.
    """
    start_time = time.time()

    # Initialize RNG
    rng = np.random.default_rng(config.random_seed)

    # Sample all parameters upfront. In sharded mode the FULL global draw list
    # is sampled (identical in every job, same seed) and this job processes
    # only its [draw_offset, draw_offset + n_samples) slice.
    print("Sampling parameters from prior distributions...")
    if config.n_total_draws is not None:
        import dataclasses as _dc

        full_cfg = _dc.replace(config, n_samples=config.n_total_draws)
        params_all = sample_parameters(full_cfg, rng)
        lo = config.draw_offset
        hi = min(lo + config.n_samples, len(params_all))
        params_list = params_all[lo:hi]
        print(
            f"Sharded mode: processing global draws [{lo}, {hi}) "
            f"of {len(params_all)}"
        )
    else:
        params_list = sample_parameters(config, rng)
    n_total = len(params_list)

    print(f"\n{'=' * 60}")
    print(f"ET Dataset Generation v3 - Random Sampling")
    print(f"{'=' * 60}")
    print(f"  Total samples:     {n_total}")
    print(f"  SNR range:         [{config.snr_min}, {config.snr_max}]")
    mass_prior_desc = (
        "uniform"
        if abs(config.mass_power_law_alpha) < 1e-10
        else f"power-law α={config.mass_power_law_alpha}"
    )
    print(
        f"  Mass1 range:       [{config.m1_min}, {config.m1_max}] M☉ ({mass_prior_desc})"
    )
    print(f"  Mass2 range:       [{config.m2_min}, m1] M☉ (uniform, m2 ≤ m1)")
    print(f"  Spin range:        [{config.spin_min}, {config.spin_max}]")
    print(f"  Inclination:       isotropic (uniform in cos)")
    print(f"  Sky location:      isotropic")
    print(f"  Approximant:       {config.approximant}")
    print(f"  f_cutoff:          {config.f_cutoff} Hz")
    print(f"  Sampling rate:     {config.sampling_rate} Hz")
    print(
        f"  Target duration:   {config.target_duration_s}s ({int(config.target_duration_s * config.sampling_rate)} samples)"
    )
    print(f"  Max natural dur:   {config.max_natural_duration_s}s")
    print(f"  Sensitivity file:  {config.sensitivity_file}")
    print(f"  Output directory:  {config.output_dir}")
    print(f"  Batch size:        {config.batch_size}")
    print(f"{'=' * 60}\n")

    # Initialize output
    os.makedirs(config.output_dir, exist_ok=True)

    # Save config
    config_path = os.path.join(config.output_dir, "generation_config.json")
    config.save_json(config_path)
    print(f"Saved configuration to: {config_path}")

    # Also save the full sampled parameters for reproducibility/analysis
    params_df = pd.DataFrame(params_list)
    params_df.to_csv(
        os.path.join(config.output_dir, "sampled_parameters.csv"),
        index_label="sample_id",
    )
    print(f"Saved sampled parameters ({n_total} rows)")

    metadata_file = os.path.join(config.output_dir, "metadata.csv")
    h5_dir = os.path.join(config.output_dir, "h5")
    os.makedirs(h5_dir, exist_ok=True)

    # Create metadata CSV header
    header_df = pd.DataFrame(columns=_METADATA_COLUMNS)
    header_df.to_csv(metadata_file, index_label="waveform_id")

    # Initialize batch storage
    batch_keys = _METADATA_COLUMNS + [
        "clean_signal_hp",
        "clean_signal_hc",
        "noise_signal",
        "noisy_signal",
        "times",
    ]
    batch_results = {key: [] for key in batch_keys}

    progress_bar = tqdm(total=n_total, desc="Generating ET dataset")
    wave_counter = 0
    skip_counter = 0
    total_saved = 0

    for i, params in enumerate(params_list):
        # Unique seed per sample (reproducible). In sharded mode the seed is
        # keyed by the GLOBAL draw index so shards reproduce the one-big-run
        # stream exactly.
        sample_seed = config.random_seed + config.draw_offset + i

        # Pre-draw chirp mass: used by the mc_min gate and (v4) the duration
        # class lookup. Both are functions of the draw only => seed-safe.
        mc = (params["mass1"] * params["mass2"]) ** 0.6 / (
            params["mass1"] + params["mass2"]
        ) ** 0.2

        # Chirp-mass floor: reject before paying for generation. Seed-safe:
        # sample_seed is tied to the draw index i, so skipping here is exactly
        # equivalent to filtering the delivered dataset afterwards.
        if config.mc_min is not None and mc < config.mc_min:
            skip_counter += 1
            progress_bar.update(1)
            continue

        # v4: per-event duration class from Mc (falls back to the global
        # target_duration_s when no class table is configured or Mc falls
        # outside every row).
        duration_s_ev = config.target_duration_s
        if config.duration_classes:
            # Look the class up with a JITTERED chirp mass (see
            # ETSamplingConfig.duration_class_mc_jitter). The jitter draws from
            # its own stream keyed by the GLOBAL draw index, so it is
            # independent of the approximant choice and shards stay
            # byte-identical. mc itself -- the mc_min gate, every label -- is
            # untouched.
            mc_lookup = mc
            if config.duration_class_mc_jitter:
                mc_floor = min(row[0] for row in config.duration_classes)
                jitter = float(
                    np.random.default_rng([sample_seed, 7]).normal(
                        0.0, config.duration_class_mc_jitter
                    )
                )
                mc_lookup = max(mc_floor, mc * (1.0 + jitter))
            for mc_lo, mc_hi, seconds in config.duration_classes:
                if mc_lookup >= mc_lo and (mc_hi is None or mc_lookup < mc_hi):
                    duration_s_ev = float(seconds)
                    break

        # v4: per-event approximant drawn from the mix. The draw uses its own
        # generator keyed by sample_seed, so the choice depends only on the
        # draw index (independent of skip history and of pycbc's noise seeds).
        approximant_ev = config.approximant
        taper_ev = config.taper_start
        if config.approximant_mix:
            names = sorted(config.approximant_mix)
            probs = np.array([config.approximant_mix[n] for n in names], dtype=float)
            probs = probs / probs.sum()
            approximant_ev = str(
                np.random.default_rng(sample_seed).choice(names, p=probs)
            )
            # With a mix, taper only native-TD approximants: IMRPhenomD events
            # stay untapered (bit-reproducible vs pure-IMRD datasets).
            taper_ev = config.taper_start and approximant_ev != "IMRPhenomD"

        # EXP: jittered merger placement (see ETSamplingConfig docstring).
        # The jitter rides on post_merger_s so every downstream consumer
        # (window arithmetic, padded path, needs_buffer_noise) inherits it.
        post_merger_s_ev = config.post_merger_s
        merger_offset_s_ev = 0.0
        if config.merger_offset_jitter_s:
            if config.post_merger_s is None:
                raise ValueError(
                    "merger_offset_jitter_s requires an explicit post_merger_s "
                    "(the legacy 10%-of-window default would make the jitter "
                    "baseline implicit)"
                )
            unit = float(
                np.random.default_rng([sample_seed, 11]).standard_normal()
            )
            j = config.merger_offset_jitter_s * unit
            # peak stays >= 0.5 s after window start, >= 0.05 s before its end
            j_lo = 0.05 - config.post_merger_s
            j_hi = (duration_s_ev - 0.5) - config.post_merger_s
            merger_offset_s_ev = min(max(j, j_lo), j_hi)
            post_merger_s_ev = config.post_merger_s + merger_offset_s_ev

        try:
            data = generate_et_waveform_v3(
                mass1=params["mass1"],
                mass2=params["mass2"],
                spin1z=params["spin1z"],
                spin2z=params["spin2z"],
                inclination=params["inclination"],
                polarization=params["polarization"],
                ra=params["ra"],
                dec=params["dec"],
                distance=config.initial_distance_mpc,
                target_snr=params["target_snr"],
                f_cutoff=config.f_cutoff,
                sampling_rate=config.sampling_rate,
                approximant=approximant_ev,
                sensitivity_file=config.sensitivity_file,
                random_seed=sample_seed,
                generation_timeout=config.generation_timeout,
                target_duration_s=duration_s_ev,
                max_natural_duration_s=config.max_natural_duration_s,
                taper_start=taper_ev,
                post_merger_s=post_merger_s_ev,
                equalize_start_f_hz=config.equalize_start_f_hz,
                plot=False,
                verbose=False,
            )

            if data is None:
                skip_counter += 1
                progress_bar.update(1)
                continue

            # Store in batch
            batch_results["mass1"].append(params["mass1"])
            batch_results["mass2"].append(params["mass2"])
            batch_results["mtotal"].append(params["mtotal"])
            batch_results["q"].append(params["q"])
            batch_results["spin1z"].append(params["spin1z"])
            batch_results["spin2z"].append(params["spin2z"])
            batch_results["chi_eff"].append(params["chi_eff"])
            batch_results["inclination"].append(params["inclination"])
            batch_results["polarization"].append(params["polarization"])
            batch_results["ra"].append(params["ra"])
            batch_results["dec"].append(params["dec"])
            batch_results["final_distance_for_snr"].append(data["scaled_distance"])
            batch_results["target_snr"].append(data["snr"])
            batch_results["natural_duration_s"].append(data["natural_duration_s"])
            batch_results["duration_status"].append(data["duration_status"])
            batch_results["signal_extent_s"].append(data["signal_extent_s"])
            batch_results["approximant"].append(approximant_ev)
            batch_results["target_duration_s"].append(duration_s_ev)
            batch_results["merger_offset_s"].append(merger_offset_s_ev)
            batch_results["clean_signal_hp"].append(data["clean_signal_hp"])
            batch_results["clean_signal_hc"].append(data["clean_signal_hc"])
            batch_results["noise_signal"].append(data["noise_signal"])
            batch_results["noisy_signal"].append(data["noisy_signal"])
            batch_results["times"].append(data["times"])

            wave_counter += 1

            # Flush batch to disk (ids offset by draw_offset in sharded mode
            # so batch files and waveform names are globally unique)
            if len(batch_results["mass1"]) >= config.batch_size:
                _save_batch_v3(
                    batch_results,
                    metadata_file,
                    h5_dir,
                    config.draw_offset + total_saved,
                )
                total_saved += len(batch_results["mass1"])
                for key in batch_results:
                    batch_results[key].clear()
                tqdm.write(
                    f"  Saved batch. Total saved: {total_saved}, "
                    f"skipped: {skip_counter}"
                )

        except Exception as e:
            tqdm.write(
                f"Unexpected error for sample {i} "
                f"(m1={params['mass1']:.1f}, m2={params['mass2']:.1f}): {e}"
            )
            skip_counter += 1

        progress_bar.update(1)

    progress_bar.close()

    # Save remaining batch
    if len(batch_results["mass1"]) > 0:
        _save_batch_v3(
            batch_results, metadata_file, h5_dir, config.draw_offset + total_saved
        )
        total_saved += len(batch_results["mass1"])

    # Summary
    elapsed = time.time() - start_time
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'=' * 60}")
    print(f"Generation complete!")
    print(f"  Generated: {wave_counter}/{n_total} ({skip_counter} skipped)")
    print(f"  Saved:     {total_saved} waveforms")
    print(f"  Time:      {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")
    print(f"  Output:    {config.output_dir}/")
    print(f"{'=' * 60}")

    return {
        "total_generated": wave_counter,
        "total_saved": total_saved,
        "total_skipped": skip_counter,
    }


# ============================================================
# Dataset loading utilities (for sharded HDF5 files)
# ============================================================
def load_dataset(output_dir, channels=("noisy_signal_hp",)):
    """
    Load a generated dataset from sharded HDF5 files.

    Parameters
    ----------
    output_dir : str
        Path to the output directory containing h5/ subdirectory and metadata.csv.
    channels : tuple of str
        Which HDF5 datasets to load per waveform.
        Options: 'times', 'clean_signal_hp', 'clean_signal_hc', 'noise_signal', 'noisy_signal_hp'

    Returns
    -------
    metadata : pd.DataFrame
        Metadata for all waveforms.
    waveforms : dict[str, np.ndarray]
        Dictionary mapping channel name -> (n_waveforms, n_samples) array, float32.

    Example
    -------
    >>> metadata, waveforms = load_dataset('et_dataset_v3')
    >>> noisy = waveforms['noisy_signal_hp']  # shape: (N, 16384)
    >>> print(metadata['mass1'].describe())
    """
    import glob

    # Load metadata
    metadata = pd.read_csv(
        os.path.join(output_dir, "metadata.csv"), index_col="waveform_id"
    )

    # Find all batch HDF5 files, sorted by offset
    h5_dir = os.path.join(output_dir, "h5")
    h5_files = sorted(glob.glob(os.path.join(h5_dir, "waveforms_batch_*.h5")))

    if not h5_files:
        raise FileNotFoundError(f"No HDF5 batch files found in {h5_dir}")

    # Collect waveforms from all shards
    all_data = {ch: [] for ch in channels}

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            for grp_name in sorted(f.keys()):
                grp = f[grp_name]
                for ch in channels:
                    all_data[ch].append(grp[ch][:])

    # Stack into arrays
    waveforms = {ch: np.stack(all_data[ch]) for ch in channels}

    print(f"Loaded {len(metadata)} waveforms from {len(h5_files)} batch files")
    for ch, arr in waveforms.items():
        print(f"  {ch}: shape={arr.shape}, dtype={arr.dtype}")

    return metadata, waveforms


# ============================================================
# Legacy functions preserved for backward compatibility
# ============================================================
def load_psd_from_file(filename, delta_f_new=0.5, min_freq=1e-6, max_freq=10000):
    """Legacy PSD loader (from v2). Prefer the in-function PSD loading in generate_et_waveform_v3."""
    try:
        data = np.loadtxt(filename)
        freqs = data[:, 0]
        psd_values = data[:, 1]

        mask = (freqs >= min_freq) & (psd_values > 0)
        freqs = freqs[mask]
        psd_values = psd_values[mask]
        if np.any(np.isnan(freqs)) or np.any(np.isnan(psd_values)):
            raise ValueError("File contains NaN values")

        new_length = int((max_freq - min_freq) / delta_f_new) + 1
        new_freqs = np.linspace(min_freq, max_freq, new_length)
        interp_func = interp1d(
            freqs, psd_values, bounds_error=False, fill_value="extrapolate"
        )
        new_psd_values = interp_func(new_freqs)
        psd_new = FrequencySeries(new_psd_values, delta_f=delta_f_new, epoch=min_freq)

        return delta_f_new, new_freqs, psd_new
    except Exception as e:
        print(f"Error loading PSD file: {str(e)}")
        raise


# ============================================================
# CLI entry point
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate ET GW dataset v3 (random sampling)"
    )
    parser.add_argument("--config", type=str, help="Path to JSON config file")
    parser.add_argument("--n-samples", type=int, help="Override number of samples")
    parser.add_argument("--snr-min", type=float, default=None, help="Override min SNR")
    parser.add_argument("--snr-max", type=float, default=None, help="Override max SNR")
    parser.add_argument("--output", type=str, help="Override output directory")
    parser.add_argument("--seed", type=int, help="Override random seed")

    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        print(f"Loading config from: {args.config}")
        cfg = ETSamplingConfig.load_json(args.config)
    else:
        print("Using default ET configuration")
        cfg = ETSamplingConfig()

    # Apply overrides
    if args.n_samples is not None:
        cfg.n_samples = args.n_samples
    if args.snr_min is not None:
        cfg.snr_min = args.snr_min
    if args.snr_max is not None:
        cfg.snr_max = args.snr_max
    if args.output is not None:
        cfg.output_dir = args.output
    if args.seed is not None:
        cfg.random_seed = args.seed

    results = generate_et_dataset_v3(cfg)
