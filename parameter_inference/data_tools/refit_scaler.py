#!/usr/bin/env python3
"""Refit and save the target scaler for an experiment whose scaler_targets.joblib was lost.

The scaler fit (`StandardScaler` / `MinMaxScaler` / `LogitBoundaryScaler` / `LogDistanceScaler`)
is deterministic given the same training array + same dataset config flags
(`target_params`, `logit_boundary`, `log_distance`, `normalize`, `min_max`, `scale_targets`).
So passing the *same JSON config* the original training used reproduces the original scaler
byte-identical (modulo float64 ordering, which sklearn's online formulae do not perturb).

Usage:
    python -m data_tools.refit_scaler \
        --config configurations/config_logit.json \
        --output /path/to/exp/scaler_targets.joblib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from joblib import dump  # noqa: E402

from config.config import Config  # noqa: E402
from main import get_data_loaders  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="JSON config matching the original run")
    p.add_argument("--output", required=True, help="Destination for scaler_targets.joblib")
    args = p.parse_args()

    cfg = Config.load_json(args.config)
    if not cfg.dataset.scale_targets:
        print("WARNING: dataset.scale_targets=false in config; the saved object may be a no-op scaler.")

    print(f"Refitting scaler from training data referenced in: {cfg.dataset.simGWpath}")
    _, _, _, scaler = get_data_loaders(cfg)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(scaler, out)
    print(f"Wrote scaler -> {out}  (type: {type(scaler).__name__})")


if __name__ == "__main__":
    main()
