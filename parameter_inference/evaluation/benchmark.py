#!/usr/bin/env python3
"""
Comprehensive benchmark for GraviBERTFlow.

Runs flow + nessai on the SAME set of N random test injections and produces
one consolidated report covering:

  1. Calibration       — PP plots per-parameter + joint HPD (KS, MAD, coverage)
  2. Truth accuracy    — MAE, CRPS, z-score, coverage (true in CI)
  3. Sharpness         — std and 90% CI width per parameter
  4. vs nessai         — JSD per-param + 2D pairs, posterior-mean offset,
                         Wasserstein-1, log-evidence, speedup

Outputs (in --output_dir):
  benchmark_summary.json   main aggregated metrics
  benchmark_report.md      human-readable Markdown report
  per_injection.csv        wide per-injection table for pandas analysis
  pp_summary.json          pp_plot.py-compatible (consumable by aggregate_results.py)
  summary_metrics.json     nessai_comparison.py-compatible (consumable by aggregate_results.py)
  pp_plot_data.npz         raw ranks + joint credible levels
  pp_per_parameter.{pdf,png}, pp_combined.{pdf,png}, pp_joint_hpd.{pdf,png}
  residual_histograms.pdf, jsd_distribution.pdf
  flow_posterior_{idx}.npy, nessai_posterior_{idx}.npy   per-injection raw samples
  benchmark_config.json    run config + git SHA for reproducibility

This script reuses FlowModelLoader / load_injection / PP plotting from pp_plot.py
and GWNessaiModel / JSD primitives from nessai_comparison.py (both are siblings).

Usage:
    python parameter_inference/benchmark.py \
        --model_path experiments/<run>/best.pth \
        --data_path data/splits_<...>/test.json \
        --config experiments/<run>/config.json \
        --et_psd_file parameter_inference/ETB_PSD.txt \
        --output_dir benchmark_results/<run> \
        --num_injections 100 \
        --num_posterior_samples 5000 \
        --nlive 1000 --n_pool 8

    # Fast PP-only iteration (no nessai)
    python parameter_inference/benchmark.py ... --skip_nessai
"""

# ===========================================================================
# Imports & sibling-import path setup
# ===========================================================================

import os
import sys

# Allow `from pp_plot import ...` when running as a script from any CWD.

import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import wasserstein_distance
from tqdm import tqdm

# pp_plot exposes FlowModelLoader with log-probs + true-log-prob support
from evaluation.pp_plot import (
    Config,
    DEFAULT_TARGET_PARAMS,
    FlowModelLoader,
    PARAM_COLORS,
    PARAM_LABELS,
    TRUTH_KEY_MAP,
    compute_summary_statistics,
    get_num_injections,
    load_injection,
    plot_pp_combined,
    plot_pp_joint_hpd,
    plot_pp_per_parameter,
)

# nessai_comparison brings GW likelihood + JSD primitives
from evaluation.nessai_comparison import (
    GWNessaiModel,
    compute_js_divergence,
    load_et_psd,
)

logging.getLogger("nessai").setLevel(logging.WARNING)
logging.getLogger("glasflow").setLevel(logging.WARNING)


# ===========================================================================
# Constants
# ===========================================================================

# Parameters used in the 4D nessai comparison space (always these four,
# regardless of model.target_params). Other targets (e.g. inclination)
# still get PP / truth / sharpness metrics but no JSD vs nessai.
NESSAI_4D_PARAMS = ["mass1", "mass2", "chi_eff", "distance"]


# ===========================================================================
# Math primitives
# ===========================================================================


def compute_crps_batch(samples: np.ndarray, true_values: np.ndarray) -> np.ndarray:
    """Vectorised CRPS over many events. Gneiting & Raftery O(N log N) identity.

    samples : [N_events, num_samples]
    true_values : [N_events]
    returns : [N_events]
    """
    sorted_samples = np.sort(samples, axis=1)
    n = sorted_samples.shape[1]
    mae_term = np.mean(np.abs(sorted_samples - true_values[:, None]), axis=1)
    weights = 2.0 * np.arange(1, n + 1) - n - 1
    spread_term = (2.0 / (n * n)) * np.sum(sorted_samples * weights, axis=1)
    return mae_term - 0.5 * spread_term


def credible_interval(samples: np.ndarray, level: float) -> Tuple[float, float]:
    """Two-tailed equal-quantile CI at the given coverage level (e.g. 0.9)."""
    lo_q = (1.0 - level) / 2.0
    hi_q = (1.0 + level) / 2.0
    lo = float(np.quantile(samples, lo_q))
    hi = float(np.quantile(samples, hi_q))
    return lo, hi


def truth_in_ci(samples: np.ndarray, true_val: float, level: float) -> bool:
    lo, hi = credible_interval(samples, level)
    return bool(lo <= true_val <= hi)


# ===========================================================================
# Per-injection diagnostics
# ===========================================================================


@dataclass
class InjectionRecord:
    """Everything we record per injection. Flat so it CSVs cleanly."""

    idx: int
    snr: float
    true_params: Dict[str, float]
    flow_time_sec: float

    # Truth metrics (per active target)
    abs_err: Dict[str, float] = field(default_factory=dict)
    z_score: Dict[str, float] = field(default_factory=dict)
    crps: Dict[str, float] = field(default_factory=dict)
    in_50: Dict[str, bool] = field(default_factory=dict)
    in_68: Dict[str, bool] = field(default_factory=dict)
    in_90: Dict[str, bool] = field(default_factory=dict)

    # Sharpness (per active target)
    posterior_mean: Dict[str, float] = field(default_factory=dict)
    posterior_std: Dict[str, float] = field(default_factory=dict)
    width_90: Dict[str, float] = field(default_factory=dict)

    # PP-plot ingredients (per active target)
    rank: Dict[str, float] = field(default_factory=dict)
    joint_credible_level: Optional[float] = None

    # vs nessai (only if nessai ran)
    nessai_time_sec: Optional[float] = None
    speedup: Optional[float] = None
    nessai_log_evidence: Optional[float] = None
    nessai_log_evidence_error: Optional[float] = None
    nessai_n_posterior: Optional[int] = None
    flow_n_posterior: Optional[int] = None
    js_per_param: Optional[Dict[str, float]] = None
    js_mean: Optional[float] = None
    js_2d_pairs: Optional[Dict[str, float]] = None
    posterior_mean_offset: Optional[Dict[str, float]] = None
    wasserstein: Optional[Dict[str, float]] = None


def compute_per_injection_diagnostics(
    flow_samples: np.ndarray,
    true_params: Dict[str, float],
    target_params: List[str],
    param_to_col: Dict[str, int],
) -> Dict[str, Dict[str, float]]:
    """Truth metrics + sharpness + PP rank for one injection.

    flow_samples : [num_samples, D] in physical units, columns match target_params order
    """
    out = {
        "abs_err": {},
        "z_score": {},
        "crps": {},
        "in_50": {},
        "in_68": {},
        "in_90": {},
        "posterior_mean": {},
        "posterior_std": {},
        "width_90": {},
        "rank": {},
    }

    for p in target_params:
        col = param_to_col[p]
        samples_p = flow_samples[:, col].astype(np.float64)
        truth_key = TRUTH_KEY_MAP[p]
        true_val = float(true_params[truth_key])

        mean = float(np.mean(samples_p))
        std = float(np.std(samples_p))

        out["posterior_mean"][p] = mean
        out["posterior_std"][p] = std
        out["abs_err"][p] = float(abs(mean - true_val))
        out["z_score"][p] = float((mean - true_val) / std) if std > 0 else float("nan")
        out["crps"][p] = float(
            compute_crps_batch(samples_p[None, :], np.array([true_val]))[0]
        )

        # Coverage flags
        out["in_50"][p] = truth_in_ci(samples_p, true_val, 0.50)
        out["in_68"][p] = truth_in_ci(samples_p, true_val, 0.68)
        out["in_90"][p] = truth_in_ci(samples_p, true_val, 0.90)

        # 90% CI width (sharpness)
        lo90, hi90 = credible_interval(samples_p, 0.90)
        out["width_90"][p] = float(hi90 - lo90)

        # PP rank: fraction of samples strictly below truth
        out["rank"][p] = float(np.mean(samples_p < true_val))

    return out


def compute_vs_nessai_diagnostics(
    flow_samples: np.ndarray,
    nessai_4d: np.ndarray,
    target_params: List[str],
    param_to_col: Dict[str, int],
) -> Dict[str, Any]:
    """JSD (1D + 2D) + posterior-mean offset (z-score units) + Wasserstein-1.

    Only computed for the 4 parameters in NESSAI_4D_PARAMS that are present
    in target_params. Other params get None in the offset/wasserstein dicts.
    """
    # Map flow columns to the 4D nessai space
    shared = [p for p in NESSAI_4D_PARAMS if p in param_to_col]
    if len(shared) < len(NESSAI_4D_PARAMS):
        missing = set(NESSAI_4D_PARAMS) - set(shared)
        raise ValueError(
            f"Model target_params is missing required nessai-comparison "
            f"params: {missing}. nessai comparison requires all of {NESSAI_4D_PARAMS}."
        )

    flow_4d = np.column_stack([flow_samples[:, param_to_col[p]] for p in NESSAI_4D_PARAMS])

    js_metrics = compute_js_divergence(flow_4d, nessai_4d, param_names=NESSAI_4D_PARAMS)

    offset = {}
    wasserstein = {}
    for i, p in enumerate(NESSAI_4D_PARAMS):
        flow_col = flow_4d[:, i]
        nes_col = nessai_4d[:, i]
        nes_std = float(np.std(nes_col))
        offset[p] = (
            float((np.mean(flow_col) - np.mean(nes_col)) / nes_std)
            if nes_std > 0
            else float("nan")
        )
        wasserstein[p] = float(wasserstein_distance(flow_col, nes_col))

    return {
        "js_per_param": js_metrics["js_per_param"],
        "js_mean": js_metrics["js_mean"],
        "js_2d_pairs": js_metrics["js_2d_pairs"],
        "posterior_mean_offset": offset,
        "wasserstein": wasserstein,
    }


# ===========================================================================
# Nessai runner
# ===========================================================================


def run_nessai(
    raw_strain: np.ndarray,
    true_params: Dict[str, float],
    duration: float,
    psd_baseline,
    cfg: "BenchmarkConfig",
    idx: int,
) -> Tuple[np.ndarray, float, float, float, int]:
    """Run nessai on one injection, return (samples_full, time_sec, logZ, logZ_err, n_post).

    samples_full has shape [n_post, 5] (5D) or [n_post, 6] (6D w/ iota).
    """
    from nessai.flowsampler import FlowSampler

    # Rebuild PSD if data duration differs from baseline
    if abs(duration - cfg.segment_duration) > 0.01:
        psd = load_et_psd(
            cfg.et_psd_file, duration, cfg.sampling_frequency, cfg.f_lower
        )
    else:
        psd = psd_baseline

    fixed_params = {
        "inclination": true_params.get("inclination", 0.0),
        "polarization": true_params.get("polarization", 0.0),
        "ra": true_params.get("ra", 0.0),
        "dec": true_params.get("dec", 0.0),
        "phase": 0.0,
    }

    gw_model = GWNessaiModel(
        strain_data=raw_strain,
        psd=psd,
        sampling_frequency=cfg.sampling_frequency,
        f_lower=cfg.f_lower,
        approximant=cfg.approximant,
        fixed_params=fixed_params,
        mass1_min=cfg.mass1_min,
        mass1_max=cfg.mass1_max,
        mass2_min=cfg.mass2_min,
        spin_min=cfg.spin_min,
        spin_max=cfg.spin_max,
        distance_min=cfg.distance_min,
        distance_max=cfg.distance_max,
        sample_inclination=cfg.sample_inclination,
    )

    nessai_outdir = os.path.join(cfg.output_dir, f"nessai_sample_{idx}")

    sampler = FlowSampler(
        gw_model,
        output=nessai_outdir,
        resume=False,
        seed=cfg.seed,
        pytorch_threads=1,
        nlive=cfg.nlive,
        n_pool=cfg.n_pool,
        stopping=cfg.stopping,
        cooldown=cfg.cooldown,
        flow_config=dict(
            n_neurons=cfg.flow_n_neurons,
            n_layers=cfg.flow_n_layers,
        ),
        plot=False,
        proposal_plots=False,
    )

    t0 = time.time()
    sampler.run(plot=False)
    elapsed = time.time() - t0

    result = sampler.posterior_samples
    cols = [
        result["mass_1"],
        result["mass_2"],
        result["spin_1z"],
        result["spin_2z"],
        result["luminosity_distance"],
    ]
    if cfg.sample_inclination:
        cols.append(result["iota"])
    samples = np.column_stack(cols)

    return (
        samples,
        elapsed,
        float(sampler.log_evidence),
        float(sampler.log_evidence_error),
        len(result),
    )


def project_nessai_to_4d(nessai_samples: np.ndarray) -> np.ndarray:
    """(m1, m2, s1z, s2z, dL[, iota]) -> (m1, m2, chi_eff, dL). Iota dropped."""
    m1 = nessai_samples[:, 0]
    m2 = nessai_samples[:, 1]
    s1z = nessai_samples[:, 2]
    s2z = nessai_samples[:, 3]
    dist = nessai_samples[:, 4]
    chi_eff = (m1 * s1z + m2 * s2z) / (m1 + m2)
    return np.column_stack([m1, m2, chi_eff, dist])


# ===========================================================================
# Plotting (diagnostic-only; PP plots come from pp_plot.py)
# ===========================================================================


def plot_residual_histograms(
    records: List[InjectionRecord], target_params: List[str], output_dir: str
) -> None:
    """Per-param histogram of z-scores. Ideal posterior ⇒ N(0,1)."""
    n = len(target_params)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    axes = axes.flatten()

    x_ref = np.linspace(-4, 4, 200)
    n01 = stats.norm.pdf(x_ref)

    for i, p in enumerate(target_params):
        ax = axes[i]
        zs = np.array([r.z_score[p] for r in records if np.isfinite(r.z_score.get(p, np.nan))])
        if len(zs) == 0:
            ax.set_title(f"{p}: no data")
            continue
        ax.hist(
            zs,
            bins=20,
            density=True,
            color=PARAM_COLORS.get(p, "#666"),
            alpha=0.55,
            edgecolor="black",
            linewidth=0.4,
        )
        ax.plot(x_ref, n01, "k--", lw=1.2, label=r"$\mathcal{N}(0,1)$")
        ax.axvline(0, color="black", lw=0.5)
        ax.set_xlim(-4, 4)
        ax.set_title(PARAM_LABELS.get(p, p), fontsize=11)
        ax.set_xlabel("z-score")
        ax.set_ylabel("density")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    for j in range(len(target_params), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Posterior-mean residuals  (z = (mean − true) / std)", fontsize=12)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(os.path.join(output_dir, f"residual_histograms.{ext}"),
                    bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_jsd_distribution(
    records: List[InjectionRecord], output_dir: str
) -> None:
    """Per-param histogram of per-injection JSD values (vs nessai). Surface outliers."""
    valid = [r for r in records if r.js_per_param is not None]
    if not valid:
        return

    params = NESSAI_4D_PARAMS
    fig, axes = plt.subplots(1, len(params), figsize=(3.6 * len(params), 3.2), squeeze=False)
    axes = axes.flatten()

    for i, p in enumerate(params):
        ax = axes[i]
        vals = np.array([r.js_per_param[p] for r in valid if r.js_per_param.get(p) is not None])
        if len(vals) == 0:
            continue
        ax.hist(
            vals,
            bins=20,
            color=PARAM_COLORS.get(p, "#666"),
            alpha=0.7,
            edgecolor="black",
            linewidth=0.4,
        )
        ax.axvline(float(np.median(vals)), color="black", linestyle="--", lw=1,
                   label=f"median = {np.median(vals):.3f}")
        ax.set_title(PARAM_LABELS.get(p, p), fontsize=11)
        ax.set_xlabel("JSD vs nessai")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-injection Jensen–Shannon divergence  (flow vs nessai)", fontsize=12)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(os.path.join(output_dir, f"jsd_distribution.{ext}"),
                    bbox_inches="tight", dpi=150)
    plt.close(fig)


# ===========================================================================
# Aggregation
# ===========================================================================


def _pct(d: List[float], q: float) -> Optional[float]:
    return float(np.percentile(d, q)) if d else None


def _mean(d: List[float]) -> Optional[float]:
    return float(np.mean(d)) if d else None


def _median(d: List[float]) -> Optional[float]:
    return float(np.median(d)) if d else None


def _std(d: List[float]) -> Optional[float]:
    return float(np.std(d)) if d else None


def aggregate(
    records: List[InjectionRecord],
    target_params: List[str],
    pp_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the cross-injection summary."""
    truth = {"per_param": {}}
    sharpness = {"per_param": {}}
    vs_nessai = {"per_param": {}, "joint": {}}

    for p in target_params:
        ae = [r.abs_err[p] for r in records if p in r.abs_err]
        zs = [r.z_score[p] for r in records if p in r.z_score and np.isfinite(r.z_score[p])]
        cr = [r.crps[p] for r in records if p in r.crps]
        in50 = [r.in_50[p] for r in records if p in r.in_50]
        in68 = [r.in_68[p] for r in records if p in r.in_68]
        in90 = [r.in_90[p] for r in records if p in r.in_90]
        std = [r.posterior_std[p] for r in records if p in r.posterior_std]
        w90 = [r.width_90[p] for r in records if p in r.width_90]

        truth["per_param"][p] = {
            "mae": _mean(ae),
            "median_abs_err": _median(ae),
            "crps_mean": _mean(cr),
            "crps_median": _median(cr),
            "z_score_mean": _mean(zs),
            "z_score_std": _std(zs),
            "coverage_50": float(np.mean(in50)) if in50 else None,
            "coverage_68": float(np.mean(in68)) if in68 else None,
            "coverage_90": float(np.mean(in90)) if in90 else None,
        }
        sharpness["per_param"][p] = {
            "posterior_std_mean": _mean(std),
            "width_90_mean": _mean(w90),
            "width_90_median": _median(w90),
        }

    has_nessai = any(r.js_per_param is not None for r in records)

    if has_nessai:
        nessai_valid = [r for r in records if r.js_per_param is not None]
        for p in NESSAI_4D_PARAMS:
            jsd = [r.js_per_param[p] for r in nessai_valid if p in r.js_per_param]
            off = [r.posterior_mean_offset[p] for r in nessai_valid
                   if r.posterior_mean_offset and p in r.posterior_mean_offset]
            wd = [r.wasserstein[p] for r in nessai_valid
                  if r.wasserstein and p in r.wasserstein]
            vs_nessai["per_param"][p] = {
                "jsd_mean": _mean(jsd),
                "jsd_median": _median(jsd),
                "jsd_max": float(np.max(jsd)) if jsd else None,
                "posterior_mean_offset_mean": _mean(off),
                "posterior_mean_offset_abs_mean": _mean([abs(x) for x in off]) if off else None,
                "wasserstein_mean": _mean(wd),
            }

        # 2D pair JSD aggregates
        pair_keys = list(nessai_valid[0].js_2d_pairs.keys()) if nessai_valid else []
        pair_means = {}
        for k in pair_keys:
            vals = [r.js_2d_pairs[k] for r in nessai_valid if k in r.js_2d_pairs]
            pair_means[k] = _mean(vals)
        vs_nessai["js_2d_pair_means"] = pair_means

        jm = [r.js_mean for r in nessai_valid if r.js_mean is not None]
        vs_nessai["js_mean_aggregate"] = {
            "mean": _mean(jm),
            "median": _median(jm),
            "max": float(np.max(jm)) if jm else None,
        }
    else:
        vs_nessai = None

    # Timing
    flow_t = [r.flow_time_sec for r in records]
    nes_t = [r.nessai_time_sec for r in records if r.nessai_time_sec is not None]
    sp = [r.speedup for r in records if r.speedup is not None]
    timing = {
        "flow_inference_sec": {
            "mean": _mean(flow_t),
            "median": _median(flow_t),
            "sum": float(np.sum(flow_t)) if flow_t else None,
        },
        "nessai_sec": (
            {
                "mean": _mean(nes_t),
                "median": _median(nes_t),
                "p10": _pct(nes_t, 10),
                "p90": _pct(nes_t, 90),
                "sum": float(np.sum(nes_t)),
            }
            if nes_t
            else None
        ),
        "speedup": (
            {
                "mean": _mean(sp),
                "median": _median(sp),
                "p10": _pct(sp, 10),
                "p90": _pct(sp, 90),
            }
            if sp
            else None
        ),
    }

    return {
        "truth_metrics": truth,
        "sharpness": sharpness,
        "vs_nessai": vs_nessai,
        "pp_calibration": pp_summary.get("per_parameter", {}),
        "joint": pp_summary.get("joint", {}),
        "timing": timing,
    }


# ===========================================================================
# Output writers
# ===========================================================================


def _git_sha(repo_dir: str) -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_dir, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def write_per_injection_csv(
    records: List[InjectionRecord], target_params: List[str], out_path: str
) -> None:
    """Wide table for pandas analysis."""
    import csv

    cols = ["idx", "snr", "flow_time_sec"]
    for p in target_params:
        cols += [
            f"{p}_true",
            f"{p}_mean",
            f"{p}_std",
            f"{p}_abs_err",
            f"{p}_z_score",
            f"{p}_crps",
            f"{p}_width_90",
            f"{p}_rank",
            f"{p}_in_50",
            f"{p}_in_68",
            f"{p}_in_90",
        ]
    cols += ["joint_credible_level"]
    cols += ["nessai_time_sec", "speedup", "nessai_log_evidence",
             "nessai_log_evidence_error", "nessai_n_posterior", "js_mean"]
    for p in NESSAI_4D_PARAMS:
        cols += [f"{p}_jsd", f"{p}_offset", f"{p}_wasserstein"]

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            row: Dict[str, Any] = {"idx": r.idx, "snr": r.snr, "flow_time_sec": r.flow_time_sec}
            for p in target_params:
                truth_key = TRUTH_KEY_MAP[p]
                row[f"{p}_true"] = r.true_params.get(truth_key)
                row[f"{p}_mean"] = r.posterior_mean.get(p)
                row[f"{p}_std"] = r.posterior_std.get(p)
                row[f"{p}_abs_err"] = r.abs_err.get(p)
                row[f"{p}_z_score"] = r.z_score.get(p)
                row[f"{p}_crps"] = r.crps.get(p)
                row[f"{p}_width_90"] = r.width_90.get(p)
                row[f"{p}_rank"] = r.rank.get(p)
                row[f"{p}_in_50"] = int(r.in_50.get(p, False))
                row[f"{p}_in_68"] = int(r.in_68.get(p, False))
                row[f"{p}_in_90"] = int(r.in_90.get(p, False))
            row["joint_credible_level"] = r.joint_credible_level
            row["nessai_time_sec"] = r.nessai_time_sec
            row["speedup"] = r.speedup
            row["nessai_log_evidence"] = r.nessai_log_evidence
            row["nessai_log_evidence_error"] = r.nessai_log_evidence_error
            row["nessai_n_posterior"] = r.nessai_n_posterior
            row["js_mean"] = r.js_mean
            for p in NESSAI_4D_PARAMS:
                row[f"{p}_jsd"] = (r.js_per_param or {}).get(p)
                row[f"{p}_offset"] = (r.posterior_mean_offset or {}).get(p)
                row[f"{p}_wasserstein"] = (r.wasserstein or {}).get(p)
            w.writerow(row)


def write_nessai_summary_json(records: List[InjectionRecord], out_path: str) -> None:
    """Schema-compatible with nessai_comparison.py / aggregate_results.py."""
    arr = []
    for r in records:
        if r.js_per_param is None:
            continue  # only include injections where nessai ran successfully
        entry = {
            "id": r.idx,
            "snr": r.snr,
            "true_params": {
                "mass_1": r.true_params.get("mass_1"),
                "mass_2": r.true_params.get("mass_2"),
                "chi_eff": r.true_params.get("chi_eff"),
                "luminosity_distance": r.true_params.get("luminosity_distance"),
                "inclination": r.true_params.get("inclination", 0.0),
            },
            "flow_time_sec": r.flow_time_sec,
            "nessai_time_sec": r.nessai_time_sec,
            "speedup": r.speedup,
            "nessai_log_evidence": r.nessai_log_evidence,
            "nessai_log_evidence_error": r.nessai_log_evidence_error,
            "nessai_n_posterior": r.nessai_n_posterior,
            "flow_n_posterior": r.flow_n_posterior,
            "js_per_param": r.js_per_param,
            "js_mean": r.js_mean,
            "js_2d_pairs": r.js_2d_pairs,
        }
        arr.append(entry)
    with open(out_path, "w") as f:
        json.dump(arr, f, indent=2)


def _fmt(v: Any, kind: str = "g") -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, float):
        if kind == "pct":
            return f"{v:.1%}"
        if kind == "sci":
            return f"{v:.2e}"
        return f"{v:.4f}"
    return str(v)


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def write_benchmark_report_md(
    summary: Dict[str, Any],
    target_params: List[str],
    n_injections: int,
    n_failed: int,
    cfg: "BenchmarkConfig",
    out_path: str,
) -> None:
    blocks: List[str] = []
    blocks.append(f"# GraviBERTFlow benchmark report\n")
    blocks.append(
        f"- **Model**: `{cfg.model_path}`\n"
        f"- **Data**: `{cfg.data_path}`\n"
        f"- **Injections**: {n_injections} processed"
        + (f" ({n_failed} failed)" if n_failed else "")
        + f", seed={cfg.seed}\n"
        f"- **Posterior samples / injection**: {cfg.num_posterior_samples}\n"
        f"- **nessai**: "
        + (
            f"nlive={cfg.nlive}, n_pool={cfg.n_pool}, "
            f"sample_inclination={cfg.sample_inclination}"
            if not cfg.skip_nessai
            else "skipped (--skip_nessai)"
        )
        + "\n"
    )

    # --- 1. Headline ---
    pp = summary.get("pp_calibration", {})
    timing = summary.get("timing", {})
    joint = summary.get("joint", {})
    headline_rows = [
        ["mean PP KS (per param avg)",
         _fmt(_mean([v.get("ks_stat") for v in pp.values() if v.get("ks_stat") is not None]))],
        ["mean PP MAD (per param avg)",
         _fmt(_mean([v.get("mean_abs_dev") for v in pp.values() if v.get("mean_abs_dev") is not None]))],
        ["joint HPD KS", _fmt(joint.get("ks_stat"))],
        ["joint HPD MAD", _fmt(joint.get("mean_abs_dev"))],
    ]
    vs = summary.get("vs_nessai")
    if vs:
        jm = vs.get("js_mean_aggregate", {})
        headline_rows += [
            ["mean js_mean vs nessai", _fmt(jm.get("mean"))],
            ["median js_mean vs nessai", _fmt(jm.get("median"))],
            ["max js_mean vs nessai", _fmt(jm.get("max"))],
            ["mean speedup", _fmt((timing.get("speedup") or {}).get("mean"))],
        ]
    blocks.append("## Headline\n\n" + _md_table(["metric", "value"], headline_rows) + "\n")

    # --- 2. Truth accuracy (MAE + median + z + coverage) ---
    truth = summary.get("truth_metrics", {}).get("per_param", {})
    headers = ["param", "MAE", "median abs err", "CRPS mean", "z mean", "z std",
               "cov 50%", "cov 68%", "cov 90%"]
    rows = []
    for p in target_params:
        t = truth.get(p, {})
        rows.append([
            PARAM_LABELS.get(p, p),
            _fmt(t.get("mae")),
            _fmt(t.get("median_abs_err")),
            _fmt(t.get("crps_mean")),
            _fmt(t.get("z_score_mean")),
            _fmt(t.get("z_score_std")),
            _fmt(t.get("coverage_50"), "pct"),
            _fmt(t.get("coverage_68"), "pct"),
            _fmt(t.get("coverage_90"), "pct"),
        ])
    blocks.append("## Truth accuracy (lower MAE/CRPS better; z≈𝒩(0,1) better; coverage close to nominal)\n\n"
                  + _md_table(headers, rows) + "\n")

    # --- 3. Sharpness ---
    sh = summary.get("sharpness", {}).get("per_param", {})
    headers = ["param", "posterior std (mean)", "90% CI width (mean)", "90% CI width (median)"]
    rows = []
    for p in target_params:
        s = sh.get(p, {})
        rows.append([
            PARAM_LABELS.get(p, p),
            _fmt(s.get("posterior_std_mean")),
            _fmt(s.get("width_90_mean")),
            _fmt(s.get("width_90_median")),
        ])
    blocks.append("## Sharpness (narrower is sharper — but must be calibrated)\n\n"
                  + _md_table(headers, rows) + "\n")

    # --- 4. PP calibration ---
    headers = ["param", "KS stat", "KS p-value", "MAD", "cov 50%", "cov 68%", "cov 90%"]
    rows = []
    for p in target_params:
        ps = pp.get(p, {})
        cov = ps.get("coverage", {})
        rows.append([
            PARAM_LABELS.get(p, p),
            _fmt(ps.get("ks_stat")),
            _fmt(ps.get("ks_pvalue")),
            _fmt(ps.get("mean_abs_dev")),
            _fmt(cov.get("50%"), "pct"),
            _fmt(cov.get("68%"), "pct"),
            _fmt(cov.get("90%"), "pct"),
        ])
    blocks.append("## PP calibration (lower KS/MAD better; coverage close to nominal)\n\n"
                  + _md_table(headers, rows) + "\n")

    # --- 5. Joint HPD ---
    cov_j = joint.get("coverage", {})
    j_rows = [
        ["KS stat", _fmt(joint.get("ks_stat"))],
        ["KS p-value", _fmt(joint.get("ks_pvalue"))],
        ["MAD", _fmt(joint.get("mean_abs_dev"))],
        ["coverage 50%", _fmt(cov_j.get("50%"), "pct")],
        ["coverage 68%", _fmt(cov_j.get("68%"), "pct")],
        ["coverage 90%", _fmt(cov_j.get("90%"), "pct")],
    ]
    blocks.append("## Joint HPD (full-posterior calibration)\n\n"
                  + _md_table(["metric", "value"], j_rows) + "\n")

    # --- 6. vs nessai ---
    if vs:
        vsp = vs.get("per_param", {})
        headers = ["param", "JSD mean", "JSD median", "JSD max",
                   "mean-offset mean", "abs-offset mean", "Wasserstein mean"]
        rows = []
        for p in NESSAI_4D_PARAMS:
            v = vsp.get(p, {})
            rows.append([
                PARAM_LABELS.get(p, p),
                _fmt(v.get("jsd_mean")),
                _fmt(v.get("jsd_median")),
                _fmt(v.get("jsd_max")),
                _fmt(v.get("posterior_mean_offset_mean")),
                _fmt(v.get("posterior_mean_offset_abs_mean")),
                _fmt(v.get("wasserstein_mean")),
            ])
        blocks.append("## vs nessai per-parameter\n\n" + _md_table(headers, rows) + "\n")

        pairs = vs.get("js_2d_pair_means", {})
        if pairs:
            pair_rows = [[k, _fmt(v)] for k, v in sorted(pairs.items())]
            blocks.append("## vs nessai 2D pair JSD (mean over injections)\n\n"
                          + _md_table(["pair", "mean JSD"], pair_rows) + "\n")
    else:
        blocks.append("## vs nessai\n\nN/A — nessai was skipped.\n")

    # --- 7. Timing ---
    rows = []
    ft = timing.get("flow_inference_sec", {})
    rows.append(["flow inference (s)", _fmt(ft.get("mean")), _fmt(ft.get("median")),
                 _fmt(ft.get("sum"))])
    nt = timing.get("nessai_sec")
    if nt:
        rows.append(["nessai sampling (s)", _fmt(nt.get("mean")), _fmt(nt.get("median")),
                     _fmt(nt.get("sum"))])
        rows.append(["nessai p10/p90 (s)", _fmt(nt.get("p10")), _fmt(nt.get("p90")), ""])
    sp = timing.get("speedup")
    if sp:
        rows.append(["speedup (×)", _fmt(sp.get("mean")), _fmt(sp.get("median")), ""])
        rows.append(["speedup p10/p90 (×)", _fmt(sp.get("p10")), _fmt(sp.get("p90")), ""])
    blocks.append("## Timing & speedup\n\n"
                  + _md_table(["metric", "mean", "median", "sum"], rows) + "\n")

    with open(out_path, "w") as f:
        f.write("\n".join(blocks))


# ===========================================================================
# Orchestration
# ===========================================================================


@dataclass
class BenchmarkConfig:
    # I/O
    model_path: str
    data_path: str
    config_path: str
    et_psd_file: str
    output_dir: str

    # Selection
    num_injections: int = 100
    num_posterior_samples: int = 5000
    seed: int = 42

    # Device
    device: str = "cuda"

    # nessai
    skip_nessai: bool = False
    nlive: int = 1000
    stopping: float = 0.1
    n_pool: int = 8
    cooldown: int = 50
    flow_n_neurons: int = 32
    flow_n_layers: int = 4
    sample_inclination: bool = True

    # Physics
    sampling_frequency: float = 4096.0
    segment_duration: float = 4.0
    f_lower: float = 10.0
    approximant: str = "IMRPhenomD"

    # Prior bounds (for nessai)
    mass1_min: float = 5.0
    mass1_max: float = 100.0
    mass2_min: float = 5.0
    spin_min: float = -0.4
    spin_max: float = 0.4
    distance_min: float = 50.0
    distance_max: float = 100000.0

    # Output toggles
    plot_corners: bool = False
    keep_npy: bool = True


def run_benchmark(cfg: BenchmarkConfig, model_config: Config) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save run config + git SHA
    run_meta = {
        "config": {k: v for k, v in cfg.__dict__.items()},
        "git_sha": _git_sha(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(cfg.output_dir, "benchmark_config.json"), "w") as f:
        json.dump(run_meta, f, indent=2)

    # --- Model ---
    print(f"Loading model from {cfg.model_path}...")
    flow_loader = FlowModelLoader(
        cfg.model_path, cfg.device, config=model_config, train_config=model_config
    )

    # --- Target params + column mapping ---
    target_params = (
        getattr(model_config.dataset, "target_params", None) or DEFAULT_TARGET_PARAMS
    )
    param_to_col = {p: i for i, p in enumerate(target_params)}
    print(f"Target params: {target_params}")

    # --- PSD baseline ---
    psd_baseline = None
    if not cfg.skip_nessai:
        print(f"Loading ET PSD from {cfg.et_psd_file}...")
        psd_baseline = load_et_psd(
            cfg.et_psd_file, cfg.segment_duration, cfg.sampling_frequency, cfg.f_lower
        )

    # --- Random injection indices (sorted, seeded) ---
    total = get_num_injections(cfg.data_path)
    n_req = min(cfg.num_injections, total)
    rng = np.random.default_rng(cfg.seed)
    indices = sorted(rng.choice(total, size=n_req, replace=False))
    print(f"Selected {n_req} random injections out of {total} total.")

    # --- Main loop ---
    records: List[InjectionRecord] = []
    failed: List[Tuple[int, str]] = []

    all_sample_log_probs: List[np.ndarray] = []
    all_true_log_probs: List[float] = []

    for idx in tqdm(indices, desc="injections"):
        try:
            raw_strain, flow_waveform, true_params, duration = load_injection(
                cfg.data_path, idx, cfg.sampling_frequency
            )

            # Flow inference with log-probs
            flow_samples, log_probs, t_flow = flow_loader.get_posterior_samples(
                flow_waveform, cfg.num_posterior_samples
            )

            # Per-injection diagnostics
            diag = compute_per_injection_diagnostics(
                flow_samples, true_params, target_params, param_to_col
            )

            rec = InjectionRecord(
                idx=int(idx),
                snr=float(true_params.get("target_snr", float("nan"))),
                true_params={k: float(v) for k, v in true_params.items()
                             if isinstance(v, (int, float))},
                flow_time_sec=float(t_flow),
                **diag,
            )

            # Joint credible level via flow log-probs
            if flow_loader.scaler_y is not None:
                true_vals_phys = np.array(
                    [true_params[TRUTH_KEY_MAP[p]] for p in target_params],
                    dtype=np.float32,
                )
                true_scaled = flow_loader.scaler_y.transform(true_vals_phys.reshape(1, -1))[0]
                true_lp = flow_loader.get_true_log_prob(flow_waveform, true_scaled)
                # 1 - (HPD level of the truth); see the note in pp_plot.py.
                rec.joint_credible_level = float(np.mean(log_probs <= true_lp))
                all_sample_log_probs.append(log_probs)
                all_true_log_probs.append(true_lp)

            # Save flow posterior
            if cfg.keep_npy:
                np.save(os.path.join(cfg.output_dir, f"flow_posterior_{idx}.npy"),
                        flow_samples)

            # --- nessai ---
            if not cfg.skip_nessai:
                try:
                    nessai_samples, t_nes, logZ, logZ_err, n_post = run_nessai(
                        raw_strain, true_params, duration, psd_baseline, cfg, int(idx)
                    )
                    nessai_4d = project_nessai_to_4d(nessai_samples)

                    if cfg.keep_npy:
                        np.save(os.path.join(cfg.output_dir,
                                             f"nessai_posterior_{idx}.npy"),
                                nessai_samples)

                    vs = compute_vs_nessai_diagnostics(
                        flow_samples, nessai_4d, target_params, param_to_col
                    )
                    rec.nessai_time_sec = float(t_nes)
                    rec.speedup = float(t_nes / max(t_flow, 1e-10))
                    rec.nessai_log_evidence = logZ
                    rec.nessai_log_evidence_error = logZ_err
                    rec.nessai_n_posterior = int(n_post)
                    rec.flow_n_posterior = int(len(flow_samples))
                    rec.js_per_param = vs["js_per_param"]
                    rec.js_mean = vs["js_mean"]
                    rec.js_2d_pairs = vs["js_2d_pairs"]
                    rec.posterior_mean_offset = vs["posterior_mean_offset"]
                    rec.wasserstein = vs["wasserstein"]

                    if cfg.plot_corners:
                        try:
                            from evaluation.nessai_comparison import plot_comparison
                            plot_comparison(
                                flow_samples, nessai_samples, true_params,
                                int(idx), cfg.output_dir,
                            )
                        except Exception as plot_err:
                            print(f"  corner plot failed for {idx}: {plot_err}")

                except Exception as ne:
                    print(f"  nessai failed on idx={idx}: {ne}")
                    failed.append((int(idx), f"nessai: {ne}"))

            records.append(rec)

        except Exception as e:
            print(f"  ERROR on idx={idx}: {e}")
            failed.append((int(idx), str(e)))

    if not records:
        print("FATAL: no injections processed successfully.")
        return

    # --- PP plots + summary ---
    active_params = target_params
    all_ranks = {p: np.array([r.rank[p] for r in records if p in r.rank])
                 for p in active_params}
    N = len(records)
    print(f"\nProcessed {N}/{n_req} injections "
          f"({len(failed)} failed) — generating plots & summaries...")

    # PP plots
    ks_per_param = plot_pp_per_parameter(all_ranks, active_params, N, cfg.output_dir)
    plot_pp_combined(all_ranks, active_params, N, cfg.output_dir)

    joint_levels_arr = np.array(
        [r.joint_credible_level for r in records if r.joint_credible_level is not None]
    )
    have_joint = len(joint_levels_arr) == N and N > 0
    if have_joint:
        plot_pp_joint_hpd(joint_levels_arr, N, cfg.output_dir)
        pp_summary = compute_summary_statistics(all_ranks, joint_levels_arr, active_params)
    else:
        print("  joint HPD: not enough data (scaler missing or partial failures)")
        pp_summary = compute_summary_statistics(all_ranks, np.array([]), active_params)
        pp_summary["joint"] = {}  # joint is meaningless without log_probs

    pp_summary["meta"] = {
        "num_injections": N,
        "num_posterior_samples": cfg.num_posterior_samples,
        "seed": cfg.seed,
        "model_path": cfg.model_path,
        "data_path": cfg.data_path,
        "mean_inference_time_sec": _mean([r.flow_time_sec for r in records]),
        "total_inference_time_sec": float(np.sum([r.flow_time_sec for r in records])),
    }

    # Raw pp data (compat with pp_plot.py downstream tools)
    pp_data = {f"rank_{p}": all_ranks[p] for p in active_params}
    pp_data["sample_indices"] = np.array([r.idx for r in records])
    pp_data["target_params"] = np.array(active_params)
    if len(joint_levels_arr) == N and N > 0:
        pp_data["joint_credible_levels"] = joint_levels_arr
    if all_true_log_probs:
        pp_data["all_true_log_probs"] = np.array(all_true_log_probs)
    np.savez(os.path.join(cfg.output_dir, "pp_plot_data.npz"), **pp_data)

    # Diagnostic plots
    plot_residual_histograms(records, active_params, cfg.output_dir)
    if not cfg.skip_nessai:
        plot_jsd_distribution(records, cfg.output_dir)

    # --- Aggregate + write everything ---
    summary = aggregate(records, active_params, pp_summary)
    summary["meta"] = {
        **pp_summary["meta"],
        "failed_indices": failed,
        "skip_nessai": cfg.skip_nessai,
        "sample_inclination": cfg.sample_inclination,
        "nlive": cfg.nlive,
    }

    with open(os.path.join(cfg.output_dir, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(cfg.output_dir, "pp_summary.json"), "w") as f:
        json.dump(pp_summary, f, indent=2)

    write_nessai_summary_json(
        records, os.path.join(cfg.output_dir, "summary_metrics.json")
    )
    write_per_injection_csv(
        records, active_params, os.path.join(cfg.output_dir, "per_injection.csv")
    )
    write_benchmark_report_md(
        summary, active_params, N, len(failed), cfg,
        os.path.join(cfg.output_dir, "benchmark_report.md"),
    )

    # --- Final stdout summary ---
    print(f"\n{'=' * 64}")
    print(f"Benchmark complete — {N}/{n_req} injections, "
          f"{len(failed)} failed")
    print(f"{'=' * 64}")
    print(f"Output dir: {cfg.output_dir}")
    print(f"  benchmark_summary.json     {os.path.getsize(os.path.join(cfg.output_dir, 'benchmark_summary.json'))} B")
    print(f"  benchmark_report.md")
    print(f"  per_injection.csv          {N} rows")
    print(f"  pp_summary.json            (compat with aggregate_results.py)")
    print(f"  summary_metrics.json       (compat with aggregate_results.py, "
          f"{sum(1 for r in records if r.js_per_param is not None)} entries)")
    print(f"  pp_*.{{pdf,png}}, residual_histograms.pdf"
          + (", jsd_distribution.pdf" if not cfg.skip_nessai else ""))


# ===========================================================================
# CLI
# ===========================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GraviBERTFlow benchmark: flow + nessai on N random injections",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_path", required=True, help="Path to best.pth")
    p.add_argument("--data_path", required=True, help="test.json or test.h5")
    p.add_argument("--config", required=True, help="Training config JSON")
    p.add_argument("--et_psd_file", required=True, help="ETB_PSD.txt")
    p.add_argument("--output_dir", default="benchmark_results")

    p.add_argument("--num_injections", type=int, default=100)
    p.add_argument("--num_posterior_samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")

    p.add_argument("--skip_nessai", action="store_true",
                   help="Skip nessai (PP/truth/sharpness only — fast)")
    p.add_argument("--nlive", type=int, default=1000)
    p.add_argument("--stopping", type=float, default=0.1)
    p.add_argument("--n_pool", type=int, default=8)
    p.add_argument("--cooldown", type=int, default=50)
    p.add_argument("--flow_n_neurons", type=int, default=32)
    p.add_argument("--flow_n_layers", type=int, default=4)
    p.add_argument("--sample_inclination", action="store_true", default=True,
                   help="Sample inclination in nessai (6D, apples-to-apples)")
    p.add_argument("--no_sample_inclination", dest="sample_inclination",
                   action="store_false")

    p.add_argument("--sampling_frequency", type=float, default=4096.0)
    p.add_argument("--segment_duration", type=float, default=4.0)
    p.add_argument("--f_lower", type=float, default=10.0)
    p.add_argument("--approximant", default="IMRPhenomD")
    p.add_argument("--mass1_min", type=float, default=5.0)
    p.add_argument("--mass1_max", type=float, default=100.0)
    p.add_argument("--mass2_min", type=float, default=5.0)
    p.add_argument("--spin_min", type=float, default=-0.4)
    p.add_argument("--spin_max", type=float, default=0.4)
    p.add_argument("--distance_min", type=float, default=50.0)
    p.add_argument("--distance_max", type=float, default=100000.0)

    p.add_argument("--plot_corners", action="store_true",
                   help="Save per-injection corner plot (off by default; ~200 MB for 100 inj.)")
    p.add_argument("--no_keep_npy", dest="keep_npy", action="store_false",
                   help="Skip saving per-injection .npy raw samples (saves ~600 MB)")
    p.set_defaults(keep_npy=True)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading training config from {args.config}...")
    model_config = Config.load_json(args.config)

    cfg = BenchmarkConfig(
        model_path=args.model_path,
        data_path=args.data_path,
        config_path=args.config,
        et_psd_file=args.et_psd_file,
        output_dir=args.output_dir,
        num_injections=args.num_injections,
        num_posterior_samples=args.num_posterior_samples,
        seed=args.seed,
        device=args.device,
        skip_nessai=args.skip_nessai,
        nlive=args.nlive,
        stopping=args.stopping,
        n_pool=args.n_pool,
        cooldown=args.cooldown,
        flow_n_neurons=args.flow_n_neurons,
        flow_n_layers=args.flow_n_layers,
        sample_inclination=args.sample_inclination,
        sampling_frequency=args.sampling_frequency,
        segment_duration=args.segment_duration,
        f_lower=args.f_lower,
        approximant=args.approximant,
        mass1_min=args.mass1_min,
        mass1_max=args.mass1_max,
        mass2_min=args.mass2_min,
        spin_min=args.spin_min,
        spin_max=args.spin_max,
        distance_min=args.distance_min,
        distance_max=args.distance_max,
        plot_corners=args.plot_corners,
        keep_npy=args.keep_npy,
    )

    run_benchmark(cfg, model_config)


if __name__ == "__main__":
    main()
