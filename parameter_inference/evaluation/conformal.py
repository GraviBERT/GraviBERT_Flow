"""Split-conformal prediction for GraviBERTFlow posteriors.

Turns the flow's approximate posterior into intervals and regions with a
finite-sample, distribution-free marginal coverage guarantee. Everything here is
post-processing of cached artifacts: it reads `posterior_samples.npy` and
`test_outputs_raw.npz` from a finished run and needs no checkpoint, no scaler,
no dataset split and no GPU.

Coverage diagnostics (empirical coverage, PP plots) are not guarantees, and
different models sit at different empirical coverage, so comparing their interval widths is comparing different things.
Conformal pins coverage to nominal by construction, which makes width the single
comparable axis across models.

Self-contained: imports nothing outside this package.

TWO QUANTILE CONVENTIONS LIVE IN THIS FILE AND THEY MUST NOT BE CONFUSED:
  * the BASE posterior credible interval uses `np.percentile(..., axis=1)` with
    numpy's default linear interpolation, matching `trainer._calibration_diagnostic`
    and `benchmark.credible_interval`, so raw widths match the trainer's `w_90`.
  * the CONFORMAL threshold is the exact `ceil((n+1)(1-alpha))`-th smallest
    calibration score, selected by partition. See `conformal_quantile` for why
    no np.quantile interpolation mode is used there.

Usage:
  python -m evaluation.conformal --run_dir experiments/<run> --mode all
  python -m evaluation.conformal --run_dir <run> --levels 0.90 --n_seeds 20 --calib_frac 0.10
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_TARGET_NAMES = ["mass1", "mass2", "chi_eff", "distance"]
DEFAULT_LEVELS = (0.50, 0.68, 0.90, 0.95)
DEFAULT_SEEDS = tuple(range(20))
# Fraction of the test set used for calibration.
DEFAULT_CALIB_FRAC = 0.10


# ---------------------------------------------------------------------------
# Core conformal primitives
# ---------------------------------------------------------------------------


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The split-conformal threshold: the k-th smallest score, k = ceil((n+1)(1-alpha)).

    Selected by explicit partition rather than np.quantile, deliberately.
    np.quantile does not have an interpolation mode that returns the k-th order
    statistic for q = k/n on all supported numpy versions: with method="higher"
    the virtual index is q*(n-1) = k - k/n, which lies in (k-1, k) whenever
    k < n, so ceil gives index k and the function returns the (k+1)-th smallest,
    off by one. method="inverted_cdf" is correct but only exists from numpy
    1.22, and the numpy version is not pinned here. The default "linear"
    interpolates between order statistics, returns a value below the required
    one and voids the guarantee outright.

    np.partition places the k-th smallest at index k-1 in O(n) and is exact on
    every version.

    Returns +inf when k > n, i.e. n < 1/alpha - 1. Callers must treat that as
    degenerate rather than falling back to max(scores): an infinite threshold is
    the honest answer, a finite one would claim coverage the sample cannot
    support.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def guarantee_upper(n_calib: int, alpha: float) -> float:
    """Upper edge of the marginal coverage band, 1 - alpha + 1/(n_calib+1).

    Split conformal guarantees coverage in [1-alpha, 1-alpha + 1/(n+1)]. Worth
    reporting: at n=2547 the band is 0.0004 wide, so conformal costs essentially
    nothing in over-coverage here.
    """
    return float(1.0 - alpha + 1.0 / (n_calib + 1))


def split_indices(n: int, calib_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random calibration/evaluation split.

    default_rng(seed) permutation; the first n_calib = max(1, int(calib_frac*n))
    events calibrate, the rest evaluate.
    """
    perm = np.random.default_rng(seed).permutation(n)
    n_calib = max(1, int(calib_frac * n))
    return perm[:n_calib], perm[n_calib:]


def _qhat_by_group(
    scores_calib: np.ndarray,
    alpha: float,
    groups_calib: Optional[np.ndarray] = None,
    groups_eval: Optional[np.ndarray] = None,
    n_eval: Optional[int] = None,
) -> Tuple[np.ndarray, Dict]:
    """Per-evaluation-point conformal threshold.

    With `groups_*` None this is one global qhat broadcast over the evaluation
    set. With groups supplied it is Mondrian (group-conditional) conformal: one
    threshold per stratum, which upgrades the guarantee from marginal to
    group-conditional.

    That matters for data with mixed duration classes: there a single global qhat gives
    90% coverage *averaged over classes*, which can mean systematic
    over-coverage of short signals and under-coverage of long ones. Marginal
    validity would hold, class-conditional validity would not.

    Returns (qhat_per_eval_point, info) where info records degeneracy per group.
    """
    if groups_calib is None:
        q = conformal_quantile(scores_calib, alpha)
        size = n_eval if n_eval is not None else 1
        return np.full(size, q), {
            "n_groups": 1,
            "degenerate": bool(not np.isfinite(q)),
            "qhat": q,
        }

    qhat = np.empty(len(groups_eval), dtype=np.float64)
    per_group, degenerate = {}, False
    for g in np.unique(groups_eval):
        m_cal = groups_calib == g
        q = conformal_quantile(scores_calib[m_cal], alpha) if m_cal.any() else float("inf")
        qhat[groups_eval == g] = q
        per_group[str(g)] = {"qhat": q, "n_calib": int(m_cal.sum())}
        degenerate |= not np.isfinite(q)
    return qhat, {
        "n_groups": len(per_group),
        "degenerate": bool(degenerate),
        "per_group": per_group,
    }


# ---------------------------------------------------------------------------
# Marginal CQR
# ---------------------------------------------------------------------------


def cqr_symmetric(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    y: np.ndarray,
    calib: np.ndarray,
    ev: np.ndarray,
    alpha: float,
    groups: Optional[np.ndarray] = None,
) -> Dict:
    """Conformalised quantile regression, one shared adjustment per tail.

    Score E = max(q_lo - y, y - q_hi): how far outside its own interval the
    truth fell (negative when comfortably inside). Band [q_lo - qhat, q_hi + qhat].

    This variant can only WIDEN. If a posterior is under-covering because it is
    systematically offset rather than too narrow, symmetric CQR still reaches
    nominal coverage but pays for it in width on both sides. Compare against
    cqr_asymmetric to separate the two failure modes.
    """
    e_cal = np.maximum(q_lo[calib] - y[calib], y[calib] - q_hi[calib])
    g_cal = None if groups is None else groups[calib]
    g_ev = None if groups is None else groups[ev]
    qhat, info = _qhat_by_group(e_cal, alpha, g_cal, g_ev, n_eval=len(ev))

    lo, hi = q_lo[ev] - qhat, q_hi[ev] + qhat
    return {
        "variant": "symmetric",
        "coverage": float(np.mean((y[ev] >= lo) & (y[ev] <= hi))),
        "width_mean": float(np.mean(hi - lo)),
        "width_median": float(np.median(hi - lo)),
        "qhat": float(np.mean(qhat)),
        **{k: v for k, v in info.items() if k != "qhat"},
    }


def cqr_asymmetric(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    y: np.ndarray,
    calib: np.ndarray,
    ev: np.ndarray,
    alpha: float,
    groups: Optional[np.ndarray] = None,
) -> Dict:
    """Two-sided CQR: independent adjustments for the lower and upper tail.

    Splitting the error budget alpha/2 per tail lets the band MOVE, not just
    grow, so it separates a systematic offset from genuine over-sharpness:

        shift = (qhat_hi - qhat_lo) / 2    how far the interval had to move
        widen = (qhat_hi + qhat_lo) / 2    how far it had to grow

    Caveat recorded in the output: the per-tail budget makes this variant
    CONSERVATIVE by union bound. It guarantees >= 1-alpha but typically achieves
    a little more, so `coverage` is reported alongside and the excess is visible.
    Never quote it as exact.
    """
    lo_cal, hi_cal = q_lo[calib] - y[calib], y[calib] - q_hi[calib]
    g_cal = None if groups is None else groups[calib]
    g_ev = None if groups is None else groups[ev]
    q_lo_hat, info_lo = _qhat_by_group(lo_cal, alpha / 2, g_cal, g_ev, n_eval=len(ev))
    q_hi_hat, info_hi = _qhat_by_group(hi_cal, alpha / 2, g_cal, g_ev, n_eval=len(ev))

    lo, hi = q_lo[ev] - q_lo_hat, q_hi[ev] + q_hi_hat
    return {
        "variant": "asymmetric",
        "coverage": float(np.mean((y[ev] >= lo) & (y[ev] <= hi))),
        "width_mean": float(np.mean(hi - lo)),
        "width_median": float(np.median(hi - lo)),
        "qhat_lo": float(np.mean(q_lo_hat)),
        "qhat_hi": float(np.mean(q_hi_hat)),
        "shift": float(np.mean(q_hi_hat - q_lo_hat) / 2),
        "widen": float(np.mean(q_hi_hat + q_lo_hat) / 2),
        "n_groups": info_lo["n_groups"],
        "degenerate": bool(info_lo["degenerate"] or info_hi["degenerate"]),
    }


# ---------------------------------------------------------------------------
# Joint regions
# ---------------------------------------------------------------------------


def joint_box_conformal(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    y: np.ndarray,
    calib: np.ndarray,
    ev: np.ndarray,
    alpha: float,
) -> Dict:
    """J0: simultaneous box over all parameters, scaled by each one's own width.

    Score s = max_j (max(q_lo_j - y_j, y_j - q_hi_j) / w_j), region
    prod_j [q_lo_j - qhat*w_j, q_hi_j + qhat*w_j].

    Headline is the single scalar (1 + 2*qhat): the factor by which the model's
    own marginal box must be inflated to cover all parameters SIMULTANEOUSLY at
    1-alpha. Physical units, volume computable, comparable across models, and it
    needs nothing beyond what is already on disk.

    Arrays are [N, n_params].
    """
    w = q_hi - q_lo
    viol = np.maximum(q_lo - y, y - q_hi) / np.where(w > 0, w, np.nan)
    s = np.nanmax(viol, axis=1)
    qhat = conformal_quantile(s[calib], alpha)

    lo, hi = q_lo[ev] - qhat * w[ev], q_hi[ev] + qhat * w[ev]
    inside = np.all((y[ev] >= lo) & (y[ev] <= hi), axis=1)
    n_par = q_lo.shape[1]
    return {
        "coverage": float(np.mean(inside)),
        "qhat": float(qhat),
        "inflation": float(1 + 2 * qhat),
        "volume_ratio": float((1 + 2 * qhat) ** n_par),
        "log_volume_mean": float(np.mean(np.sum(np.log(hi - lo), axis=1))),
        "coverage_raw": float(np.all((y[ev] >= q_lo[ev]) & (y[ev] <= q_hi[ev]), axis=1).mean()),
        "degenerate": bool(not np.isfinite(qhat)),
    }


def joint_density_conformal(
    log_probs: np.ndarray, calib: np.ndarray, ev: np.ndarray, alpha: float
) -> Dict:
    """J1: density level set, score s = -log p(y|x).

    The conformal guarantee holds: validity needs only an exchangeable scalar
    score, and this is a fixed deterministic function of (x, y).

    WHAT IT DOES NOT LICENSE, and the JSON says so too. `log_probs` is the
    density in SCALED space, i.e. log p_z(T(y)|x) for the fixed per-coordinate
    scaler T. By change of variables the physical density carries an extra
    log|det J_T(y)| that is not constant in y, so this region is the pullback of
    a scaled-space level set, NOT the minimum-volume physical HPD region. Do not
    call it an HPD region. And t_hat is comparable across models only if they
    share a scaler, which cannot be checked without the scaler files, so treat
    it as a per-model number.

    No volume is reported: computing one needs the density at the posterior
    SAMPLES, and `all_sample_log_probs` is computed in the trainer but never
    persisted. Hence "volume_available": false rather than a silently absent key.
    """
    s = -np.asarray(log_probs, dtype=np.float64)
    t_hat = conformal_quantile(s[calib], alpha)
    return {
        "coverage": float(np.mean(s[ev] <= t_hat)),
        "t_hat": float(t_hat),
        "score_space": "scaled",
        "volume_available": False,
        "note": (
            "level set of the scaled-space density; not the physical HPD region, "
            "and t_hat is comparable across models only under an identical scaler"
        ),
        "degenerate": bool(not np.isfinite(t_hat)),
    }


# ---------------------------------------------------------------------------
# Artifact loading and the quantile cache
# ---------------------------------------------------------------------------


def find_runs_by_nll(runs_root, nll: float, tol: float = 5e-4) -> List[str]:
    """All test_results dirs whose test_nll matches, sorted for determinism.

    Runs are identified by their test NLL (a 4-decimal fingerprint), not by
    directory name.

    `runs_root` may be one path or a list of paths.
    """
    roots = [runs_root] if isinstance(runs_root, str) else list(runs_root)
    paths = []
    for r in roots:
        paths += glob.glob(os.path.join(r, "**", "test_results.json"), recursive=True)
    hits = []
    for p in sorted(set(paths)):
        try:
            with open(p) as f:
                v = json.load(f).get("test_nll")
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if v is not None and abs(float(v) - nll) < tol:
            hits.append(os.path.dirname(p))
    return hits


# Path fragments marking resumed runs; on an NLL tie the non-resumed run wins.
DEPRIORITIZE = ("continued", "_resume", "_cont")


def resolve_run_by_nll(
    runs_root,
    nll: float,
    tol: float = 5e-4,
    deprioritize: Sequence[str] = DEPRIORITIZE,
) -> Tuple[Optional[str], Dict]:
    """Pick a single run for an NLL, preferring the primary over a continuation.

    A resumed run can share its parent's test NLL, so an NLL match alone
    cannot separate them and filesystem order must not decide.

    Resolution order:
      1. exactly one match -> take it;
      2. several matches, exactly one of which is not a continuation -> take
         that one, and say so;
      3. several non-continuation matches with identical test_results.json ->
         interchangeable, take the first;
      4. anything else -> return None. The caller must disambiguate.

    Case 2 still records whether the payloads agreed. When they do not, the
    preference is applied but flagged, because then the two directories are
    genuinely different runs and the choice is a real decision, not a formality.
    """
    hits = find_runs_by_nll(runs_root, nll, tol)
    info = {"n_hits": len(hits), "hits": hits}
    if not hits:
        return None, info
    if len(hits) == 1:
        info["resolution"] = "unique"
        return hits[0], info

    payloads = []
    for h in hits:
        with open(os.path.join(h, "test_results.json")) as f:
            payloads.append(json.load(f))
    identical = all(p == payloads[0] for p in payloads[1:])
    info["identical_test_results"] = identical

    primary = [h for h in hits if not any(d in h.lower() for d in deprioritize)]
    if len(primary) == 1:
        info["resolution"] = "preferred primary over continuation"
        info["rejected"] = [h for h in hits if h != primary[0]]
        if not identical:
            info["warning"] = (
                "candidates differ beyond test_results.json; the primary was "
                "taken by name preference, not because they are equivalent"
            )
        return primary[0], info

    if identical:
        info["resolution"] = "identical test_results.json; interchangeable"
        return (primary or hits)[0], info

    info["resolution"] = "AMBIGUOUS: several runs share this NLL but differ elsewhere"
    return None, info


def _resolve_test_results(run_dir: str) -> str:
    """Accept either <run> or <run>/test_results."""
    if os.path.isfile(os.path.join(run_dir, "posterior_samples.npy")):
        return run_dir
    cand = os.path.join(run_dir, "test_results")
    if os.path.isfile(os.path.join(cand, "posterior_samples.npy")):
        return cand
    raise FileNotFoundError(f"no posterior_samples.npy under {run_dir} or {cand}")


def _level_pcts(levels: Sequence[float]) -> np.ndarray:
    """Equal-tailed percentile pairs for each credible level, as [n_levels, 2]."""
    lv = np.asarray(levels, dtype=np.float64)
    return np.stack([(1 - lv) / 2 * 100, (1 + lv) / 2 * 100], axis=1)


def build_quantile_cache(
    run_dir: str,
    target_names: Sequence[str] = DEFAULT_TARGET_NAMES,
    levels: Sequence[float] = DEFAULT_LEVELS,
    cache_path: Optional[str] = None,
    rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Reduce the [N, S, D] posterior array to the quantiles conformal needs.

    Conformal only ever touches q_lo, q_hi and y per (parameter, level), so the
    posterior array is read once (mmap, per-parameter slicing) and cached.

    Returns {"q": [n_params, n_levels, 2, N], "targets": [N, n_params], ...}.
    Base intervals use np.percentile's default linear interpolation on purpose:
    that is what `trainer` and `benchmark.credible_interval` use, so the raw
    widths reproduce the trainer's w_90.
    """
    tdir = _resolve_test_results(run_dir)
    if cache_path is None:
        cache_path = os.path.join(tdir, "conformal", "quantile_cache.npz")

    if os.path.isfile(cache_path) and not rebuild:
        z = np.load(cache_path, allow_pickle=False)
        if (
            list(z["target_names"]) == list(target_names)
            and np.allclose(z["levels"], np.asarray(levels))
            and "ranks" in z.files
        ):
            return {k: z[k] for k in z.files}

    npz_path = os.path.join(tdir, "test_outputs_raw.npz")
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(
            f"{npz_path} missing: this run has posteriors but no ground-truth "
            "targets (eval-only dirs are like this), so conformal cannot run"
        )
    raw = np.load(npz_path)
    targets = np.asarray(raw["targets"], dtype=np.float64)

    samples = np.load(os.path.join(tdir, "posterior_samples.npy"), mmap_mode="r")
    n, _, d = samples.shape
    if d != len(target_names):
        raise ValueError(f"{tdir}: posterior has {d} params, expected {len(target_names)}")
    if targets.shape != (n, d):
        raise ValueError(f"{tdir}: targets {targets.shape} vs posterior {(n, d)}")

    pcts = _level_pcts(levels)
    q = np.empty((d, len(levels), 2, n), dtype=np.float64)
    # Percentile ranks live here too so the 611 MB array is read once for both
    # conformal and the PP/KS diagnostics in m1_offset_check.
    ranks = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        col = np.asarray(samples[:, :, j], dtype=np.float32)
        # Row alignment guard: cheap, and it fails loudly if one artifact is ever
        # regenerated without the other.
        if j == 0 and "predictions" in raw:
            if not np.allclose(col.mean(axis=1), raw["predictions"][:, 0], rtol=1e-4, atol=1e-4):
                raise ValueError(
                    f"{tdir}: mean(posterior_samples) != predictions for {target_names[0]}; "
                    "posterior_samples.npy and test_outputs_raw.npz are out of sync"
                )
        q[j] = np.percentile(col, pcts.ravel(), axis=1).reshape(len(levels), 2, n)
        # Strict `<`, matching pp_plot.py and visualizer.plot_pp_rank_based.
        ranks[:, j] = np.mean(col < targets[:, j][:, None], axis=1)
        del col

    out = {
        "q": q,
        "targets": targets,
        "ranks": ranks,
        "levels": np.asarray(levels, dtype=np.float64),
        "target_names": np.asarray(list(target_names)),
    }
    if "log_probs" in raw:
        out["log_probs"] = np.asarray(raw["log_probs"], dtype=np.float64)
    if "predictions" in raw and "uncertainties" in raw:
        # z = (posterior mean - truth)/posterior std, the sign convention of
        # benchmark.compute_per_injection_diagnostics, so z_score_mean is
        # directly comparable with the benchmark output.
        u = np.asarray(raw["uncertainties"], dtype=np.float64)
        out["z_scores"] = np.where(
            u > 0, (np.asarray(raw["predictions"], dtype=np.float64) - targets) / u, np.nan
        )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------


def _agg(records: List[Dict]) -> Dict:
    """Collapse per-seed records into mean/std/min/max per numeric key.

    Note: the per-seed guarantee is exact.
    The mean over seeds estimates the expected width and the std is split noise,
    NOT uncertainty in the coverage guarantee.
    """
    keys = [k for k in records[0] if isinstance(records[0][k], (int, float, bool))]
    out = {}
    for k in keys:
        v = np.asarray([r[k] for r in records], dtype=np.float64)
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
        }
    return out


def run_marginal_conformal(
    cache: Dict[str, np.ndarray],
    levels: Sequence[float] = DEFAULT_LEVELS,
    calib_frac: float = DEFAULT_CALIB_FRAC,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    variants: Sequence[str] = ("symmetric", "asymmetric"),
    group_key: Optional[np.ndarray] = None,
) -> Dict:
    """Per-parameter conformal intervals at each credible level.

    Emits BOTH width_raw_full (all N, which must reproduce test_results.json)
    and width_raw_eval (the evaluation subset). Every ratio uses the eval one:
    conformal widths live on ~90% of the events, so dividing them by the
    full-set width would be comparing different populations.
    """
    q, targets = cache["q"], cache["targets"]
    names = [str(x) for x in cache["target_names"]]
    cache_levels = list(np.round(cache["levels"], 10))
    n = targets.shape[0]

    out: Dict = {"per_parameter": {}, "meta": {}}
    for j, name in enumerate(names):
        out["per_parameter"][name] = {}
        for level in levels:
            li = cache_levels.index(round(float(level), 10))
            q_lo, q_hi, y = q[j, li, 0], q[j, li, 1], targets[:, j]
            alpha = 1.0 - float(level)

            per_variant: Dict[str, List[Dict]] = {v: [] for v in variants}
            raw_eval = []
            for seed in seeds:
                calib, ev = split_indices(n, calib_frac, seed)
                raw_eval.append(
                    {
                        "coverage_raw": float(
                            np.mean((y[ev] >= q_lo[ev]) & (y[ev] <= q_hi[ev]))
                        ),
                        "width_raw_eval_mean": float(np.mean(q_hi[ev] - q_lo[ev])),
                        "width_raw_eval_median": float(np.median(q_hi[ev] - q_lo[ev])),
                    }
                )
                if "symmetric" in variants:
                    per_variant["symmetric"].append(
                        cqr_symmetric(q_lo, q_hi, y, calib, ev, alpha, group_key)
                    )
                if "asymmetric" in variants:
                    per_variant["asymmetric"].append(
                        cqr_asymmetric(q_lo, q_hi, y, calib, ev, alpha, group_key)
                    )

            n_calib = max(1, int(calib_frac * n))
            entry = {
                "raw_full": {
                    "coverage": float(np.mean((y >= q_lo) & (y <= q_hi))),
                    "width_mean": float(np.mean(q_hi - q_lo)),
                    "width_median": float(np.median(q_hi - q_lo)),
                },
                "raw_eval": _agg(raw_eval),
                "n_calib": n_calib,
                "n_eval": n - n_calib,
                "guarantee": [float(level), guarantee_upper(n_calib, alpha)],
            }
            for v in variants:
                agg = _agg(per_variant[v])
                w_raw = entry["raw_eval"]["width_raw_eval_mean"]["mean"]
                w_raw_med = entry["raw_eval"]["width_raw_eval_median"]["mean"]
                agg["width_ratio_mean"] = agg["width_mean"]["mean"] / w_raw
                agg["width_ratio_median"] = agg["width_median"]["mean"] / w_raw_med
                entry[v] = agg
            out["per_parameter"][name][f"{level:.2f}"] = entry

    out["meta"] = {
        "n_events": int(n),
        "calib_frac": float(calib_frac),
        "n_seeds": len(seeds),
        "seeds": list(map(int, seeds)),
        "mondrian": group_key is not None,
    }
    return out


def run_joint_conformal(
    cache: Dict[str, np.ndarray],
    level: float = 0.90,
    calib_frac: float = DEFAULT_CALIB_FRAC,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict:
    """J0 (scaled box) and, when log_probs are present, J1 (density level set)."""
    q, targets = cache["q"], cache["targets"]
    cache_levels = list(np.round(cache["levels"], 10))
    li = cache_levels.index(round(float(level), 10))
    q_lo, q_hi = q[:, li, 0].T, q[:, li, 1].T  # -> [N, n_params]
    n, alpha = targets.shape[0], 1.0 - float(level)

    box, dens = [], []
    for seed in seeds:
        calib, ev = split_indices(n, calib_frac, seed)
        box.append(joint_box_conformal(q_lo, q_hi, targets, calib, ev, alpha))
        if "log_probs" in cache:
            dens.append(joint_density_conformal(cache["log_probs"], calib, ev, alpha))

    out = {"level": float(level), "J0_box": _agg(box)}
    if dens:
        out["J1_density"] = _agg(dens)
        out["J1_density"]["score_space"] = "scaled"
        out["J1_density"]["volume_available"] = False
    else:
        out["J1_density"] = {"available": False, "reason": "log_probs absent from test_outputs_raw.npz"}
    return out


def analyse_run(
    run_dir: str,
    target_names: Sequence[str] = DEFAULT_TARGET_NAMES,
    levels: Sequence[float] = DEFAULT_LEVELS,
    calib_frac: float = DEFAULT_CALIB_FRAC,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    mode: str = "all",
    rebuild_cache: bool = False,
) -> Dict:
    cache = build_quantile_cache(run_dir, target_names, levels, rebuild=rebuild_cache)
    res: Dict = {"run_dir": os.path.abspath(run_dir), "target_names": list(target_names)}
    if mode in ("marginal", "all"):
        res["marginal"] = run_marginal_conformal(cache, levels, calib_frac, seeds)
    if mode in ("joint", "all"):
        res["joint"] = run_joint_conformal(cache, 0.90, calib_frac, seeds)
    return res


def print_marginal(res: Dict, level: str = "0.90") -> None:
    m = res["marginal"]["per_parameter"]
    print(
        f"\n{'param':10s} {'cov_raw':>8s} {'w_raw':>12s} "
        f"{'cov_sym':>8s} {'w_sym':>12s} {'ratio':>7s} "
        f"{'cov_asy':>8s} {'w_asy':>12s} {'ratio':>7s} {'shift':>10s}"
    )
    for name, per_level in m.items():
        e = per_level[level]
        s, a = e["symmetric"], e["asymmetric"]
        print(
            f"{name:10s} {e['raw_full']['coverage']:8.4f} {e['raw_full']['width_mean']:12.5g} "
            f"{s['coverage']['mean']:8.4f} {s['width_mean']['mean']:12.5g} "
            f"{s['width_ratio_mean']:7.4f} "
            f"{a['coverage']['mean']:8.4f} {a['width_mean']['mean']:12.5g} "
            f"{a['width_ratio_mean']:7.4f} {a['shift']['mean']:10.4g}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--mode", default="all", choices=["marginal", "joint", "all"])
    ap.add_argument("--target_names", nargs="+", default=DEFAULT_TARGET_NAMES)
    ap.add_argument("--levels", nargs="+", type=float, default=list(DEFAULT_LEVELS))
    ap.add_argument("--calib_frac", type=float, default=DEFAULT_CALIB_FRAC)
    ap.add_argument("--n_seeds", type=int, default=len(DEFAULT_SEEDS))
    ap.add_argument("--output_dir", default=None, help="default: <run>/test_results/conformal")
    ap.add_argument("--rebuild_cache", action="store_true")
    args = ap.parse_args()

    res = analyse_run(
        args.run_dir,
        args.target_names,
        args.levels,
        args.calib_frac,
        tuple(range(args.n_seeds)),
        args.mode,
        args.rebuild_cache,
    )

    out_dir = args.output_dir or os.path.join(_resolve_test_results(args.run_dir), "conformal")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "conformal.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)

    if "marginal" in res and "0.90" in next(iter(res["marginal"]["per_parameter"].values())):
        print_marginal(res)
    if "joint" in res:
        b = res["joint"]["J0_box"]
        print(
            f"\njoint J0: coverage {b['coverage']['mean']:.4f} "
            f"(raw {b['coverage_raw']['mean']:.4f}), inflation {b['inflation']['mean']:.4f}, "
            f"volume ratio {b['volume_ratio']['mean']:.4f}"
        )
        d = res["joint"].get("J1_density", {})
        if d.get("available") is not False:
            print(
                f"joint J1: coverage {d['coverage']['mean']:.4f}, "
                f"t_hat {d['t_hat']['mean']:.4f} nat (scaled space, no volume)"
            )
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
