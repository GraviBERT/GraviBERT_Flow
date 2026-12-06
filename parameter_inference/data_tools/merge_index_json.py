"""Merge two dataset index JSONs (train.json/val.json style) into a mixed index.

Used for the mixed-approximant experiment: a balanced draw from an IMRPhenomD
index and a SEOBNRv4 index, written as ONE index whose entries are namespaced
by their dataset directory so a single `source_dir` (the common data/ parent)
resolves both. Compatible with dataset/lazy_dataset.py `_resolve_shard_paths`,
which joins each relative entry path against `source_dir` (or the runtime
`lazy_data_root` override on cluster scratch — stage BOTH dataset dirs under
the same root, preserving their names).

Example:
  python -m data_tools.merge_index_json \
      --input_a data/splits_et_dataset_v3_300k/train.json \
      --input_b data/splits_seobnr_dataset_v4_36k/train.json \
      --n_per_source 12000 --seed 42 \
      --output data/splits_mixed_imrd_seobnr_24k/train.json

Entries are drawn per source with a seeded permutation (prefix property: a
smaller n_per_source with the same seed gives a strict subset), concatenated,
then shuffled once so sequential readers see interleaved sources.
"""

import argparse
import json
import os

import numpy as np


def load_index(path):
    with open(path) as f:
        idx = json.load(f)
    if "entries" not in idx or not idx.get("source_dir"):
        raise ValueError(f"{path}: not a v3 index JSON with source_dir + entries")
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_a", required=True)
    ap.add_argument("--input_b", required=True)
    ap.add_argument("--n_per_source", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--source_root",
        default=None,
        help="Common parent dir for the merged index's source_dir "
        "(default: the shared parent of the two inputs' source_dirs)",
    )
    args = ap.parse_args()

    idx_a = load_index(args.input_a)
    idx_b = load_index(args.input_b)

    tags, roots = [], []
    for idx, path in [(idx_a, args.input_a), (idx_b, args.input_b)]:
        src = os.path.normpath(idx["source_dir"])
        tags.append(os.path.basename(src))
        roots.append(os.path.dirname(src))
    if tags[0] == tags[1]:
        raise ValueError(f"both inputs resolve to dataset dir {tags[0]!r} — cannot namespace")

    source_root = args.source_root
    if source_root is None:
        if roots[0] != roots[1]:
            raise ValueError(
                f"source_dirs have different parents ({roots[0]} vs {roots[1]}); "
                f"pass --source_root explicitly"
            )
        source_root = roots[0]

    rng = np.random.default_rng(args.seed)
    merged = []
    for idx, tag in [(idx_a, tags[0]), (idx_b, tags[1])]:
        entries = idx["entries"]
        if len(entries) < args.n_per_source:
            raise ValueError(f"{tag}: only {len(entries)} entries < {args.n_per_source}")
        pick = rng.permutation(len(entries))[: args.n_per_source]
        for i in pick:
            e = entries[int(i)]
            shard = e["shard"]
            if os.path.isabs(shard):
                raise ValueError(f"{tag}: absolute shard path {shard!r} — expected relative")
            merged.append({"shard": os.path.join(tag, shard), "group": e["group"]})

    order = rng.permutation(len(merged))
    merged = [merged[int(i)] for i in order]

    out = {
        "entries": merged,
        "source_dir": source_root,
        "provenance": {
            "inputs": [os.path.abspath(args.input_a), os.path.abspath(args.input_b)],
            "tags": tags,
            "n_per_source": args.n_per_source,
            "seed": args.seed,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(
        f"wrote {args.output}: {len(merged)} entries "
        f"({args.n_per_source} x {tags[0]} + {args.n_per_source} x {tags[1]}), "
        f"source_dir={source_root}"
    )


if __name__ == "__main__":
    main()
