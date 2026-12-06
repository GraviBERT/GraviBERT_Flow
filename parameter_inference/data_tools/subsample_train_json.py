#!/usr/bin/env python3
"""Create nested random subsets of an existing train.json index file.

Used for scaling-law experiments: train_10k ⊂ train_30k ⊂ train_100k ⊂ train.json.
Smaller subsets are strict subsets of larger ones (after a single shuffle), so
the same first N samples appear in every subset of size ≥ N.

Sizes ≥ total_entries are skipped with a warning (the full train.json IS the
N=full case — no need to duplicate it).

Usage:
    python -m data_tools.subsample_train_json \
        --input  data/splits_et_dataset_v3_300k/train.json \
        --output_dir data/splits_et_dataset_v3_300k \
        --sizes 10000 30000 100000 \
        --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Path to train.json (the full split index)")
    p.add_argument("--output_dir", required=True, help="Directory to write train_{N}.json files into")
    p.add_argument("--sizes", type=int, nargs="+", required=True,
                   help="Desired subset sizes, e.g. 10000 30000 100000")
    p.add_argument("--seed", type=int, default=42, help="Shuffle seed (default 42)")
    args = p.parse_args()

    src = Path(args.input)
    out_dir = Path(args.output_dir)

    # Open the input first so a wrong cwd fails without side effects.
    with src.open() as f:
        index = json.load(f)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = index["entries"]
    total = len(entries)
    print(f"Loaded {total} entries from {src}")

    # One shuffle, then take prefixes — guarantees nested subsets.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(total)
    shuffled = [entries[i] for i in perm]

    source_dir = index.get("source_dir")

    for size in sorted(set(args.sizes)):
        if size >= total:
            print(f"  skipping size={size}: >= total {total} (use train.json directly)")
            continue
        subset = {"entries": shuffled[:size]}
        if source_dir is not None:
            subset["source_dir"] = source_dir
        out_path = out_dir / f"train_{size}.json"
        with out_path.open("w") as f:
            json.dump(subset, f)
        print(f"  wrote {out_path} ({size} entries)")


if __name__ == "__main__":
    main()
