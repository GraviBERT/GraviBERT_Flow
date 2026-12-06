"""
Lazy-loading HDF5 dataset.

Instead of loading all waveforms into RAM upfront, this module reads them
on-demand from HDF5 files.  Targets are still scanned eagerly (they are small)
so that a scaler can be fitted before training starts.
"""

import json
import os
from collections import defaultdict

import h5py
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset

from dataset.dataset import (
    DEFAULT_TARGET_PARAMS,
    PARAM_REGISTRY,
    get_target_config,
)


def _resolve_shard_paths(entries, source_dir, data_root):
    """
    Resolve shard paths in index entries to absolute paths.

    If ``data_root`` is provided, relative shard paths are resolved against it.
    Otherwise, they are resolved against ``source_dir`` (written into the index
    by prepare_dataset.py).  Already-absolute paths (from legacy indices) are
    used as-is.
    """
    base = data_root or source_dir
    if not base:
        return entries  # paths must already be absolute (legacy)

    resolved = []
    for entry in entries:
        shard = entry["shard"]
        if not os.path.isabs(shard):
            shard = os.path.join(base, shard)
        resolved.append({"shard": shard, "group": entry["group"]})
    return resolved


class LazyHDF5Dataset(Dataset):
    """
    A PyTorch Dataset that reads waveforms lazily from HDF5 files.

    Targets (4 floats per sample) are held in RAM.  Waveforms (~16 KB each)
    are read from disk on every __getitem__ call, keeping memory usage low.

    Supports both:
      - JSON index files (from prepare_dataset.py --format index)
      - Single HDF5 files (legacy)
    """

    def __init__(self, file_path, max_length, signal_key, targets=None, data_root="",
                 target_keys=None, length_classes=None, allow_resize=False):
        """
        Args:
            file_path: Path to .json index or .h5 file.
            max_length: Desired waveform length (samples).
            signal_key: HDF5 dataset key for the waveform (e.g. 'noisy_signal_hp').
            targets: Optional pre-computed target array (n, D).  If None, targets
                     are scanned from the file(s).
            data_root: Override directory for resolving relative shard paths in
                       JSON index files (e.g. $SCRATCHDIR/dataset).
            target_keys: List of HDF5 attribute keys to extract as targets.
                         Defaults to the legacy 4-param list.
            length_classes: not supported (a non-empty value raises).
            allow_resize: allow truncate/pad when a waveform is not
                         `max_length` samples long (off by default).
        """
        if length_classes:
            raise NotImplementedError(
                "LazyHDF5Dataset does not support variable-length data "
                f"(length_classes={sorted(length_classes)}). Set "
                "lazy_loading=false, or drop length_classes."
            )
        self.max_length = (max_length // 64) * 64
        self.allow_resize = allow_resize
        self.signal_key = signal_key
        self.target_keys = target_keys or [PARAM_REGISTRY[p][0] for p in DEFAULT_TARGET_PARAMS]

        if file_path.endswith(".json"):
            self._init_from_index(file_path, data_root)
        else:
            self._init_from_h5(file_path)

        if targets is not None:
            self.targets = targets
        else:
            self.targets = self._scan_targets()

    def _init_from_index(self, index_path, data_root):
        with open(index_path, "r") as f:
            index = json.load(f)
        source_dir = index.get("source_dir", "")
        entries = _resolve_shard_paths(index["entries"], source_dir, data_root)
        self._entries = entries  # list of {"shard": ..., "group": ...}
        self._mode = "index"

    def _init_from_h5(self, h5_path):
        self._h5_path = h5_path
        # Read group names once (lightweight — only keys, no data)
        with h5py.File(h5_path, "r") as f:
            self._group_names = list(f.keys())
        self._mode = "h5"

    def _scan_targets(self):
        """Eagerly read all target attributes (small: 4 floats per sample)."""
        if self._mode == "index":
            return self._scan_targets_from_index()
        else:
            return self._scan_targets_from_h5()

    def _scan_targets_from_index(self):
        n = len(self._entries)
        targets = np.empty((n, len(self.target_keys)), dtype=np.float32)
        shard_to_indices = defaultdict(list)
        for i, entry in enumerate(self._entries):
            shard_to_indices[entry["shard"]].append((i, entry["group"]))
        for shard_path, items in shard_to_indices.items():
            with h5py.File(shard_path, "r") as f:
                for i, group_name in items:
                    grp = f[group_name]
                    for j, key in enumerate(self.target_keys):
                        targets[i, j] = float(grp.attrs[key])
        return targets

    def _scan_targets_from_h5(self):
        n = len(self._group_names)
        targets = np.empty((n, len(self.target_keys)), dtype=np.float32)
        with h5py.File(self._h5_path, "r") as f:
            for i, name in enumerate(self._group_names):
                grp = f[name]
                for j, key in enumerate(self.target_keys):
                    targets[i, j] = float(grp.attrs[key])
        return targets

    def _read_waveform(self, idx):
        """Read a single waveform from disk and preprocess it."""
        if self._mode == "index":
            entry = self._entries[idx]
            with h5py.File(entry["shard"], "r") as f:
                raw = np.array(f[entry["group"]][self.signal_key], dtype=np.float32)
        else:
            with h5py.File(self._h5_path, "r") as f:
                raw = np.array(
                    f[self._group_names[idx]][self.signal_key], dtype=np.float32
                )

        # Same preprocessing as dataset.py: scale by 1e21, truncate/pad
        waveform = raw * 1e21
        length = len(waveform)
        if length != self.max_length and not self.allow_resize:
            # Refuse silent resizing unless allow_resize=True.
            raise ValueError(
                f"Waveform length {length} != max_length {self.max_length} "
                f"(index {idx}). The lazy loader would "
                f"{'front-truncate' if length > self.max_length else 'left-pad'} "
                "it. Use the eager loader (lazy_loading=false) for "
                "variable-length data, or pass allow_resize=True."
            )
        if length > self.max_length:
            waveform = waveform[-self.max_length :]
        elif length < self.max_length:
            pad = self.max_length - length
            waveform = np.pad(waveform, (pad, 0), "constant", constant_values=0)
        return waveform

    def __len__(self):
        if self._mode == "index":
            return len(self._entries)
        return len(self._group_names)

    def __getitem__(self, idx):
        waveform = self._read_waveform(idx)
        x = torch.from_numpy(waveform)
        y = torch.from_numpy(self.targets[idx].copy())
        return x, y


def _signal_key_for_config(config):
    """Pick the HDF5 signal key based on dataset name."""
    if config.name == "IDataset":
        return "clean_signal_hp"
    return "noisy_signal_hp"


def get_lazy_dataset(config, val_path=None, test_path=None):
    """
    Build lazy datasets and fit a target scaler on the training targets.

    Returns (train_ds, val_ds, test_ds, scaler_y).

    NOTE: not used right now. main.py loads supervised data eagerly
    (dataset.get_dataset) and ignores lazy_loading / lazy_data_root.
    """
    max_length = config.t_samples
    signal_key = _signal_key_for_config(config)
    data_root = getattr(config, "lazy_data_root", "") or ""
    # Fail at construction, not at the first __getitem__ deep inside a run.
    length_classes = getattr(config, "length_classes", None)

    # Resolve target parameters from config
    target_params = getattr(config, "target_params", None) or DEFAULT_TARGET_PARAMS
    target_keys, logit_bounds, log_columns = get_target_config(target_params)
    print(f"[lazy] Target parameters: {target_params} -> HDF5 keys: {target_keys}")

    if data_root:
        print(f"[lazy] Resolving shard paths against data_root: {data_root}")

    print(f"[lazy] Scanning training targets from: {config.simGWpath}")
    train_ds = LazyHDF5Dataset(
        config.simGWpath, max_length, signal_key, data_root=data_root,
        target_keys=target_keys, length_classes=length_classes,
    )

    print(f"[lazy] Scanning validation targets from: {val_path}")
    val_ds = LazyHDF5Dataset(
        val_path, max_length, signal_key, data_root=data_root,
        target_keys=target_keys, length_classes=length_classes,
    )

    print(f"[lazy] Scanning test targets from: {test_path}")
    test_ds = LazyHDF5Dataset(
        test_path, max_length, signal_key, data_root=data_root,
        target_keys=target_keys, length_classes=length_classes,
    )

    print(
        f"[lazy] Samples — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}"
    )

    # Fit scaler on training targets, then transform all splits in-place
    from dataset.dataset import _build_scaler

    scaler_y = _build_scaler(config, logit_bounds, log_columns)

    if scaler_y:
        train_ds.targets = scaler_y.fit_transform(train_ds.targets)
        val_ds.targets = scaler_y.transform(val_ds.targets)
        test_ds.targets = scaler_y.transform(test_ds.targets)

    from dataset.dataset import print_target_stats

    print_target_stats(train_ds.targets, "train", names=target_params)

    return train_ds, val_ds, test_ds, scaler_y


def get_lazy_loaders(config, train_ds, val_ds, test_ds):
    """
    Create DataLoaders from lazy datasets.

    Uses num_workers=0 by default (HDF5 files are not fork-safe without
    special handling).  Set config.num_workers > 0 only if your HDF5 library
    supports it or you are using the 'spawn' multiprocessing start method.
    """
    batch_size = config.batch_size
    num_workers = config.num_workers if hasattr(config, "num_workers") else 0
    pin_memory = config.pin_memory if hasattr(config, "pin_memory") else False
    seed = config.seed

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=config.shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
