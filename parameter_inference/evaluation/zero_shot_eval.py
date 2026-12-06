"""Zero-shot evaluation of a trained GraviBERTFlow model on an out-of-domain
test set (cross-PSD transfer experiment: ET-trained flow applied to LIGO data).

This is the "no adaptation" baseline of the three-way transfer comparison
(zero-shot / fine-tuned transfer / from-scratch). The model and its target
scaler are taken AS TRAINED on the source (ET) domain — nothing is re-fit on
the target (LIGO) domain. That is the whole point of "zero-shot": the source
scaler's StandardScaler mean/std stay frozen.

Output `test_results.json` matches the schema of `trainer.py::_test_flow_model`
so `aggregate_results.py` ingests it unchanged.

Why a dedicated script and not `main.py --test_only`: `get_dataset` always
re-fits the target scaler on `simGWpath` and `model_pipeline` overwrites
`scaler_targets.joblib` — that would silently replace the ET scaler with a
LIGO-fit one (scientifically wrong) and is destructive.

Local smoke test:
  python -m evaluation.zero_shot_eval --model_path <ET best.pth> \
      --data_path <ligo test.json> \
      --config configurations/config_log_pretrained_ema.json \
      --num_posterior_samples 50 --max_injections 5 --device cpu \
      --output_dir /tmp/zs_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, r2_score
from tqdm import tqdm

# Importing pp_plot registers the sys.modules shim that lets joblib resolve the
# scaler classes pickled under the original `dataset.dataset` module path
# (see the shim in pp_plot.py). It also gives us FlowModelLoader + data loaders.
from evaluation.pp_plot import (
    FlowModelLoader,
    TRUTH_KEY_MAP,
    get_num_injections,
    load_injection,
)
from config.config import Config
from trainer.visualizer import Visualizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True,
                   help="Path to the source-domain (ET) best.pth")
    p.add_argument("--data_path", required=True,
                   help="Target-domain (LIGO) test.json index file")
    p.add_argument("--config", required=True,
                   help="Source-domain training config JSON (architecture only)")
    p.add_argument("--scaler_path", default="",
                   help="Explicit path to the ET scaler_targets.joblib. "
                        "If empty, FlowModelLoader auto-detects it next to the model.")
    p.add_argument("--num_posterior_samples", type=int, default=1500)
    p.add_argument("--max_injections", type=int, default=0,
                   help="Cap on injections evaluated (0 = whole test set)")
    p.add_argument("--sampling_frequency", type=float, default=4096.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_dir", default="zero_shot_results")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    config = Config.load_json(args.config)
    target_params = (
        getattr(config.dataset, "target_params", None)
        or ["mass1", "mass2", "chi_eff", "distance"]
    )
    print(f"Target params (flow column order): {target_params}")

    # --- Load model + ET scaler ---
    flow_loader = FlowModelLoader(args.model_path, device=args.device, config=config)
    if args.scaler_path:
        print(f"Overriding scaler with explicit --scaler_path: {args.scaler_path}")
        flow_loader.scaler_y = joblib.load(args.scaler_path)

    scaler = flow_loader.scaler_y
    assert scaler is not None, (
        "No scaler available. Zero-shot evaluation REQUIRES the source-domain "
        "(ET) scaler — pass it via --scaler_path. Refusing to run, because "
        "evaluating without the ET scaler (or with a LIGO-fit one) is invalid."
    )
    # Surface the frozen ET-domain normalisation so the run log is self-documenting.
    print(f"Scaler type: {type(scaler).__name__}")
    inner = getattr(scaler, "inner", None)
    if inner is not None and hasattr(inner, "mean_"):
        print(f"  inner StandardScaler mean_:  {np.asarray(inner.mean_)}")
        print(f"  inner StandardScaler scale_: {np.asarray(inner.scale_)}")

    # --- Iterate target-domain injections ---
    n_total = get_num_injections(args.data_path)
    n_eval = n_total if args.max_injections <= 0 else min(args.max_injections, n_total)
    print(f"Evaluating {n_eval}/{n_total} LIGO test injections, "
          f"{args.num_posterior_samples} posterior samples each.")

    all_targets, all_means, all_stds, all_samples = [], [], [], []
    test_nll_sum = 0.0
    n_done = 0

    for idx in tqdm(range(n_eval), desc="Zero-shot eval"):
        try:
            _, flow_waveform, true_params, _ = load_injection(
                args.data_path, idx, args.sampling_frequency
            )
        except Exception as e:
            print(f"  ERROR on index {idx}: {e}")
            continue

        true_physical = np.array(
            [true_params[TRUTH_KEY_MAP[p]] for p in target_params], dtype=np.float32
        )
        # test_nll: log_prob of the true params, transformed by the ET scaler.
        true_scaled = scaler.transform(true_physical.reshape(1, -1))[0]
        true_log_prob = flow_loader.get_true_log_prob(flow_waveform, true_scaled)
        test_nll_sum += -true_log_prob

        # Posterior samples come back already inverse-transformed (physical space).
        samples, _, _ = flow_loader.get_posterior_samples(
            flow_waveform, args.num_posterior_samples
        )  # [num_samples, D]

        all_targets.append(true_physical)
        all_means.append(samples.mean(axis=0))
        all_stds.append(samples.std(axis=0, ddof=1))
        all_samples.append(samples)
        n_done += 1

    if n_done == 0:
        raise RuntimeError("No injections evaluated successfully.")

    all_targets = np.vstack(all_targets)               # [N, D]
    all_means = np.vstack(all_means)                   # [N, D]
    all_stds = np.vstack(all_stds)                     # [N, D]
    all_samples = np.stack(all_samples, axis=0)        # [N, num_samples, D]
    test_nll = test_nll_sum / n_done

    np.save(os.path.join(args.output_dir, "posterior_samples.npy"), all_samples)
    print(f"\nZero-shot test NLL: {test_nll:.4f}  ({n_done} injections)")

    # --- Per-parameter metrics (same formulas as _test_flow_model) ---
    results = {"test_nll": float(test_nll),
               "num_posterior_samples": args.num_posterior_samples}

    for i, name in enumerate(target_params):
        true_vals = all_targets[:, i]
        pred_vals = all_means[:, i]
        samples_i = all_samples[:, :, i]               # [N, num_samples]

        ci_5 = np.percentile(samples_i, 5, axis=1)
        ci_50 = np.percentile(samples_i, 50, axis=1)
        ci_95 = np.percentile(samples_i, 95, axis=1)
        ci_25 = np.percentile(samples_i, 25, axis=1)
        ci_75 = np.percentile(samples_i, 75, axis=1)
        ci_16 = np.percentile(samples_i, 16, axis=1)
        ci_84 = np.percentile(samples_i, 84, axis=1)
        crps = Visualizer.compute_crps_batch(samples_i, true_vals)

        results[f"{name}_mae"] = float(mean_absolute_error(true_vals, pred_vals))
        results[f"{name}_mae_median"] = float(mean_absolute_error(true_vals, ci_50))
        results[f"{name}_r2"] = float(r2_score(true_vals, pred_vals))
        results[f"{name}_mean_std"] = float(np.mean(all_stds[:, i]))
        results[f"{name}_90_ci_width"] = float(np.mean(ci_95 - ci_5))
        results[f"{name}_50_ci_coverage"] = float(
            np.mean((true_vals >= ci_25) & (true_vals <= ci_75)))
        results[f"{name}_68_ci_coverage"] = float(
            np.mean((true_vals >= ci_16) & (true_vals <= ci_84)))
        results[f"{name}_90_ci_coverage"] = float(
            np.mean((true_vals >= ci_5) & (true_vals <= ci_95)))
        results[f"{name}_crps"] = float(np.mean(crps))
        print(f"  {name}: MAE={results[f'{name}_mae']:.4f}  "
              f"R2={results[f'{name}_r2']:.4f}  "
              f"CRPS={results[f'{name}_crps']:.4f}  "
              f"cov90={results[f'{name}_90_ci_coverage']:.3f}")

    results["overall_mae"] = float(mean_absolute_error(all_targets, all_means))
    results["overall_r2"] = float(r2_score(all_targets, all_means))

    out_json = os.path.join(args.output_dir, "test_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    sys.exit(main())
