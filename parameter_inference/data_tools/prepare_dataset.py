"""
Unified dataset preparation script for GraviBERT.

Reads sharded HDF5 batch files produced by noise_data_gen_v3.py, splits them
into train/val/test sets, and optionally creates smaller training subsets.

Supports two output formats:
  - "index" (default): lightweight JSON index files that reference original shards.
    No data is copied — ideal for large datasets and constrained environments (e.g. Colab).
  - "h5": copies waveform groups into new HDF5 files (legacy behaviour).

Usage examples:
    # Index-based split (default, no HDF5 copying)
    python -m data_tools.prepare_dataset --input_dir et_dataset_v3 --output_dir splits

    # Legacy HDF5-copy split
    python -m data_tools.prepare_dataset --input_dir et_dataset_v3 --output_dir splits --format h5

    # Custom ratios + training subsets
    python -m data_tools.prepare_dataset --input_dir et_dataset_v3 --output_dir splits \
        --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
        --subsets 10000 20000 50000

    # 90/5/5 split with a different seed
    python -m data_tools.prepare_dataset --input_dir et_dataset_v3 --output_dir splits \
        --train-ratio 0.9 --val-ratio 0.05 --test-ratio 0.05 --seed 123
"""

import os
import json
import glob
import argparse
import numpy as np
import h5py
from tqdm import tqdm
from typing import List, Tuple


def scan_shards(input_dir: str) -> List[Tuple[str, str]]:
    """
    Scan the h5/ subdirectory for all batch files and collect (file_path, group_name) pairs.

    Parameters
    ----------
    input_dir : str
        Root output directory from noise_data_gen_v3 (must contain h5/ subdirectory).

    Returns
    -------
    list of (str, str)
        Sorted list of (h5_file_path, group_name) tuples.
    """
    h5_dir = os.path.join(input_dir, 'h5')
    if not os.path.isdir(h5_dir):
        raise FileNotFoundError(f"Expected h5/ subdirectory not found in {input_dir}")

    abs_input_dir = os.path.abspath(input_dir)
    batch_files = sorted(
        os.path.abspath(p) for p in glob.glob(os.path.join(h5_dir, 'waveforms_batch_*.h5'))
    )
    if not batch_files:
        raise FileNotFoundError(f"No waveforms_batch_*.h5 files found in {h5_dir}")

    all_keys = []
    for h5_path in batch_files:
        # Store path relative to input_dir so the index is portable
        rel_path = os.path.relpath(h5_path, abs_input_dir)
        with h5py.File(h5_path, 'r') as f:
            for group_name in sorted(f.keys()):
                all_keys.append((rel_path, group_name))

    if not all_keys:
        raise ValueError("No waveform groups found across all batch files")

    return all_keys


def collect_strata(
    input_dir: str,
    all_keys: List[Tuple[str, str]],
    attr_names: List[str],
) -> List[tuple]:
    """Read the given group attributes for every key -> tuple label per key.

    Attribute reads only (no waveform data); used for stratified splitting.
    """
    abs_input_dir = os.path.abspath(input_dir)
    by_shard = {}
    for i, (rel_path, group) in enumerate(all_keys):
        by_shard.setdefault(rel_path, []).append((i, group))
    labels = [None] * len(all_keys)
    for rel_path, entries in by_shard.items():
        with h5py.File(os.path.join(abs_input_dir, rel_path), 'r') as f:
            for i, group in entries:
                attrs = f[group].attrs
                labels[i] = tuple(attrs.get(a, "?") for a in attr_names)
    return labels


def split_keys(
    all_keys: List[Tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    strata: List[tuple] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Shuffle and split keys into train/val/test sets.

    Parameters
    ----------
    all_keys : list of (str, str)
        All (h5_path, group_name) pairs.
    train_ratio, val_ratio, test_ratio : float
        Split fractions (must sum to 1.0).
    seed : int
        Random seed for reproducibility.
    strata : list of tuple, optional
        Per-key stratum labels (see collect_strata).  When given, the split is
        performed within each stratum, and the returned TRAIN list is ordered
        as a proportional interleave of the strata so that ANY prefix of it is
        approximately stratified — create_subsets takes subsets from the front,
        so nested subsets inherit the stratification for free.

    Returns
    -------
    train_keys, val_keys, test_keys : lists of (str, str)
    """
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.4f}")

    rng = np.random.default_rng(seed)
    n = len(all_keys)

    if strata is not None:
        if len(strata) != n:
            raise ValueError("strata length must match all_keys")
        train_pairs, val_idx_all, test_idx_all = [], [], []
        for label in sorted(set(strata)):
            idx = np.array([i for i in range(n) if strata[i] == label])
            rng.shuffle(idx)
            ns = len(idx)
            ns_val = int(round(ns * val_ratio))
            ns_test = int(round(ns * test_ratio))
            ns_train = ns - ns_val - ns_test
            # position u in (0,1]: merging strata sorted by u gives every
            # prefix ~proportional representation of each stratum
            for pos, i in enumerate(idx[:ns_train]):
                train_pairs.append(((pos + 1) / ns_train, int(i)))
            val_idx_all.extend(idx[ns_train:ns_train + ns_val].tolist())
            test_idx_all.extend(idx[ns_train + ns_val:].tolist())
        train_pairs.sort()
        train_idx = np.array([i for _, i in train_pairs])
        val_idx = np.array(val_idx_all)
        test_idx = np.array(test_idx_all)
        rng.shuffle(val_idx)
        rng.shuffle(test_idx)
    else:
        indices = np.arange(n)
        rng.shuffle(indices)
        n_val = int(round(n * val_ratio))
        n_test = int(round(n * test_ratio))
        n_train = n - n_val - n_test
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

    train_keys = [all_keys[i] for i in train_idx]
    val_keys = [all_keys[i] for i in val_idx]
    test_keys = [all_keys[i] for i in test_idx]

    return train_keys, val_keys, test_keys


def write_split(
    split_keys: List[Tuple[str, str]],
    output_path: str,
    desc: str
):
    """
    Write a list of (h5_path, group_name) pairs into a new HDF5 file.

    Groups are re-indexed sequentially as waveform_000000, waveform_000001, etc.
    Each source group is copied entirely (datasets + attributes) via h5py.copy.

    Parameters
    ----------
    split_keys : list of (str, str)
        The (source_h5_path, source_group_name) pairs to include.
    output_path : str
        Path for the output HDF5 file.
    desc : str
        Label for the progress bar (e.g., "train", "val").
    """
    # Group keys by source file to minimize file open/close overhead
    by_file = {}
    for idx, (h5_path, group_name) in enumerate(split_keys):
        by_file.setdefault(h5_path, []).append((idx, group_name))

    with h5py.File(output_path, 'w') as f_out:
        for h5_path in tqdm(sorted(by_file.keys()), desc=f"Writing {desc}", unit="shard"):
            entries = by_file[h5_path]
            with h5py.File(h5_path, 'r') as f_in:
                for new_idx, src_group in entries:
                    new_name = f"waveform_{new_idx:06d}"
                    f_in.copy(src_group, f_out, name=new_name)


def create_subsets(
    train_keys: List[Tuple[str, str]],
    subset_sizes: List[int],
    output_dir: str
):
    """
    Create nested training subsets.

    The train_keys list is already shuffled, so subsets are taken from the front.
    A subset of size N is always a strict subset of any larger subset.

    Parameters
    ----------
    train_keys : list of (str, str)
        Shuffled training (h5_path, group_name) pairs.
    subset_sizes : list of int
        Desired subset sizes.
    output_dir : str
        Directory to write subset files.
    """
    n_train = len(train_keys)

    for size in sorted(subset_sizes):
        if size > n_train:
            print(f"WARNING: Subset size {size} exceeds training set size {n_train}. Skipping.")
            continue

        subset_keys = train_keys[:size]
        output_path = os.path.join(output_dir, f'train_{size}.h5')
        write_split(subset_keys, output_path, desc=f"train_{size}")
        print(f"  Created subset: {output_path} ({size} samples)")


def write_split_index(
    split_keys: List[Tuple[str, str]],
    output_path: str,
    source_dir: str = None,
):
    """
    Write a JSON index file that references original shard files and group names.

    No HDF5 data is copied — the index file is a lightweight manifest that the
    dataset loader can use to read samples directly from the source shards.

    Shard paths are stored relative to ``source_dir`` (the dataset root).
    The loader resolves them at runtime against ``source_dir`` or a user-provided
    ``data_root`` override — making the index portable across machines.

    Parameters
    ----------
    split_keys : list of (str, str)
        The (relative_shard_path, group_name) pairs to include.
    output_path : str
        Path for the output JSON file.
    source_dir : str, optional
        Absolute path to the original dataset root.  Written into the index so
        the loader can resolve relative shard paths without extra configuration.
    """
    entries = [
        {"shard": h5_path, "group": group_name}
        for h5_path, group_name in split_keys
    ]
    index = {"entries": entries}
    if source_dir is not None:
        index["source_dir"] = os.path.abspath(source_dir)
    with open(output_path, 'w') as f:
        json.dump(index, f)


def create_subsets_index(
    train_keys: List[Tuple[str, str]],
    subset_sizes: List[int],
    output_dir: str,
    source_dir: str = None,
):
    """
    Create nested training subset index files.

    The train_keys list is already shuffled, so subsets are taken from the front.
    A subset of size N is always a strict subset of any larger subset.

    Parameters
    ----------
    train_keys : list of (str, str)
        Shuffled training (h5_path, group_name) pairs.
    subset_sizes : list of int
        Desired subset sizes.
    output_dir : str
        Directory to write subset index files.
    source_dir : str, optional
        Absolute path to the original dataset root.
    """
    n_train = len(train_keys)

    for size in sorted(subset_sizes):
        if size > n_train:
            print(f"WARNING: Subset size {size} exceeds training set size {n_train}. Skipping.")
            continue

        subset_keys = train_keys[:size]
        output_path = os.path.join(output_dir, f'train_{size}.json')
        write_split_index(subset_keys, output_path, source_dir=source_dir)
        print(f"  Created subset index: {output_path} ({size} samples)")


def prepare_dataset(
    input_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    subset_sizes: List[int] = None,
    seed: int = 42,
    fmt: str = 'index',
    stratify_by: List[str] = None,
):
    """
    Main dataset preparation pipeline.

    Parameters
    ----------
    input_dir : str
        Root output directory from noise_data_gen_v3.
    output_dir : str
        Where to write split files (and subsets).
    train_ratio, val_ratio, test_ratio : float
        Split fractions (must sum to 1.0).
    subset_sizes : list of int, optional
        Training subset sizes to create.
    seed : int
        Random seed.
    fmt : str
        Output format: "index" (JSON index files, default) or "h5" (HDF5 copies).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Scan shards
    print(f"Scanning shards in {input_dir}/h5/ ...")
    all_keys = scan_shards(input_dir)
    print(f"Found {len(all_keys)} total waveforms across {len(set(p for p, _ in all_keys))} batch files.")

    # Step 2: Split
    strata = None
    if stratify_by:
        print(f"Reading strata attributes {stratify_by} ...")
        strata = collect_strata(input_dir, all_keys, stratify_by)
        from collections import Counter
        for label, cnt in sorted(Counter(strata).items()):
            print(f"  stratum {label}: {cnt}")
    print(f"\nSplitting with ratios: train={train_ratio}, val={val_ratio}, test={test_ratio} (seed={seed})")
    train_keys, val_keys, test_keys = split_keys(
        all_keys, train_ratio, val_ratio, test_ratio, seed, strata=strata
    )

    print(f"\nSplit summary:")
    print(f"  Training:   {len(train_keys)} samples ({len(train_keys)/len(all_keys):.1%})")
    print(f"  Validation: {len(val_keys)} samples ({len(val_keys)/len(all_keys):.1%})")
    print(f"  Test:       {len(test_keys)} samples ({len(test_keys)/len(all_keys):.1%})")

    # Step 3: Write splits
    abs_input_dir = os.path.abspath(input_dir)
    print(f"\nWriting splits to {output_dir}/ (format={fmt}) ...")
    if fmt == 'index':
        ext = '.json'
        write_split_index(train_keys, os.path.join(output_dir, f'train{ext}'), source_dir=input_dir)
        write_split_index(val_keys, os.path.join(output_dir, f'val{ext}'), source_dir=input_dir)
        write_split_index(test_keys, os.path.join(output_dir, f'test{ext}'), source_dir=input_dir)
    else:
        ext = '.h5'
        # Resolve relative shard paths back to absolute for HDF5 copy mode
        def _abs_keys(keys):
            return [(os.path.join(abs_input_dir, p), g) for p, g in keys]
        write_split(_abs_keys(train_keys), os.path.join(output_dir, f'train{ext}'), desc="train")
        write_split(_abs_keys(val_keys), os.path.join(output_dir, f'val{ext}'), desc="val")
        write_split(_abs_keys(test_keys), os.path.join(output_dir, f'test{ext}'), desc="test")

    # Step 4: Create subsets
    if subset_sizes:
        print(f"\nCreating training subsets: {sorted(subset_sizes)} ...")
        if fmt == 'index':
            create_subsets_index(train_keys, subset_sizes, output_dir, source_dir=input_dir)
        else:
            create_subsets(_abs_keys(train_keys), subset_sizes, output_dir)

    # Step 5: Save split metadata
    split_info = {
        'source_dir': os.path.abspath(input_dir),
        'total_samples': len(all_keys),
        'train_samples': len(train_keys),
        'val_samples': len(val_keys),
        'test_samples': len(test_keys),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed,
        'format': fmt,
        'subsets': sorted(subset_sizes) if subset_sizes else [],
    }
    info_path = os.path.join(output_dir, 'split_info.json')
    with open(info_path, 'w') as f:
        json.dump(split_info, f, indent=2)

    print(f"\nSaved split info to {info_path}")
    print("Done!")

    return split_info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Prepare ML dataset from sharded v3 HDF5 output: split into train/val/test and optionally create training subsets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input_dir et_dataset_v3 --output_dir splits
  %(prog)s --input_dir et_dataset_v3 --output_dir splits --subsets 10000 20000
  %(prog)s --input_dir et_dataset_v3 --output_dir splits --train-ratio 0.9 --val-ratio 0.05 --test-ratio 0.05
        """
    )
    parser.add_argument(
        '--input_dir', type=str, required=True,
        help="Path to the v3 output directory (must contain h5/ subdirectory with batch files)."
    )
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help="Directory to write train.h5, val.h5, test.h5, and optional subsets."
    )
    parser.add_argument(
        '--train-ratio', type=float, default=0.8,
        help="Fraction of data for the training set (default: 0.8)."
    )
    parser.add_argument(
        '--val-ratio', type=float, default=0.1,
        help="Fraction of data for the validation set (default: 0.1)."
    )
    parser.add_argument(
        '--test-ratio', type=float, default=0.1,
        help="Fraction of data for the test set (default: 0.1)."
    )
    parser.add_argument(
        '--subsets', nargs='+', type=int, default=None,
        help="List of training subset sizes to create (e.g., 10000 20000 50000)."
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help="Random seed for reproducible splits (default: 42)."
    )
    parser.add_argument(
        '--format', type=str, default='index', choices=['index', 'h5'],
        help="Output format: 'index' writes lightweight JSON index files (default), "
             "'h5' copies data into new HDF5 files (legacy)."
    )
    parser.add_argument(
        '--stratify-by', type=str, default=None,
        help="Comma-separated group-attribute names (e.g. "
             "'target_duration_s,approximant'). Splits AND subsets keep the "
             "joint proportions of these attributes (v4 variable-length data)."
    )

    args = parser.parse_args()

    prepare_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        subset_sizes=args.subsets,
        seed=args.seed,
        fmt=args.format,
        stratify_by=args.stratify_by.split(',') if args.stratify_by else None,
    )
