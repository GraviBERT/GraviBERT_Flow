"""
Dataset handling script. Here, we define the dataset loaders and preprocessings.
"""

import json
import math
import os
from collections import defaultdict
from functools import partial

import h5py
import numpy as np
import pandas as pd

# ----------------------------------------------------------#
import torch

# ----------------------------------------------------------#
from library import *
from scipy import signal as scipy_signal
from scipy.special import expit  # sigmoid
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ── Parameter registry ────────────────────────────────────
# Maps user-facing name -> (hdf5_attribute_key, physical_bounds_or_None, transform_type)
#   transform_type: "logit" for bounded params, "log" for semi-bounded (distance), None otherwise
PARAM_REGISTRY = {
    "mass1":       ("mass1",                  (5.0, 150.0),        "logit"),
    "mass2":       ("mass2",                  (5.0, 150.0),        "logit"),
    "chi_eff":     ("chi_eff",                (-1.0, 1.0),         "logit"),
    "distance":    ("final_distance_for_snr", None,                "log"),
    "inclination": ("inclination",            (0.0, math.pi),      "logit"),
}

DEFAULT_TARGET_PARAMS = ["mass1", "mass2", "chi_eff", "distance"]


def get_target_config(target_params=None):
    """
    Derive HDF5 keys, scaler metadata from a list of parameter names.

    Returns
    -------
    target_keys : list[str]
        HDF5 attribute keys in column order.
    logit_bounds : dict[int, tuple[float, float]]
        Column index -> (lo, hi) for logit-transformed params.
    log_columns : list[int]
        Column indices that get a log transform (e.g. distance).
    """
    if target_params is None:
        target_params = DEFAULT_TARGET_PARAMS

    target_keys = []
    logit_bounds = {}
    log_columns = []

    for i, p in enumerate(target_params):
        if p not in PARAM_REGISTRY:
            raise ValueError(
                f"Unknown target parameter '{p}'. "
                f"Supported: {list(PARAM_REGISTRY.keys())}"
            )
        hdf5_key, bounds, transform = PARAM_REGISTRY[p]
        target_keys.append(hdf5_key)
        if transform == "logit" and bounds is not None:
            logit_bounds[i] = bounds
        elif transform == "log":
            log_columns.append(i)

    return target_keys, logit_bounds, log_columns


# Legacy module-level constants (computed from defaults for backward compatibility)
TARGET_KEYS, _, _ = get_target_config(DEFAULT_TARGET_PARAMS)

TARGET_NAMES = list(DEFAULT_TARGET_PARAMS)

# Index of distance in the default target array
DISTANCE_COL = DEFAULT_TARGET_PARAMS.index("distance") if "distance" in DEFAULT_TARGET_PARAMS else None


class LogitBoundaryScaler:
    """
    Applies logit/log transforms to bounded/semi-bounded columns before
    StandardScaler, and the corresponding inverse transforms after.

    Parameters
    ----------
    bounds : dict[int, tuple[float, float]]
        Column index -> (lo, hi) hard physical bounds.  These columns are
        normalised to (0, 1), clipped to [eps, 1-eps], then logit-transformed.
    log_columns : list[int]
        Column indices with only a lower bound (e.g. distance).  np.log is
        applied (with a small floor to avoid log(0)).
    eps : float
        Small value to avoid logit(0) and logit(1).
    """

    def __init__(self, bounds=None, log_columns=None, eps=1e-6):
        self.bounds = bounds or {}
        self.log_columns = log_columns or []
        self.eps = eps
        self.inner = StandardScaler()

    def _forward(self, y):
        """Apply logit/log transforms (returns a copy)."""
        y = y.copy()
        for col, (lo, hi) in self.bounds.items():
            normed = (y[:, col] - lo) / (hi - lo)
            normed = np.clip(normed, self.eps, 1.0 - self.eps)
            y[:, col] = np.log(normed / (1.0 - normed))  # logit
        for col in self.log_columns:
            y[:, col] = np.log(np.maximum(y[:, col], self.eps))
        return y

    def fit_transform(self, y):
        return self.inner.fit_transform(self._forward(y))

    def transform(self, y):
        return self.inner.transform(self._forward(y))

    def inverse_transform(self, y):
        """Inverse-transform supporting 2-D (N, D) and 3-D (N, S, D) arrays."""
        orig_shape = y.shape
        if y.ndim == 3:
            n, s, d = y.shape
            y = y.reshape(-1, d)

        out = self.inner.inverse_transform(y).copy()

        for col, (lo, hi) in self.bounds.items():
            out[..., col] = expit(out[..., col]) * (hi - lo) + lo
        for col in self.log_columns:
            out[..., col] = np.exp(out[..., col])

        if len(orig_shape) == 3:
            out = out.reshape(orig_shape)
        return out


class LogDistanceScaler:
    """
    Wraps a sklearn scaler and transparently applies log/exp to the distance
    column.

    - fit_transform / transform: applies np.log to distance BEFORE the inner scaler
    - inverse_transform: applies the inner scaler first, then np.exp to distance
    """

    def __init__(self, inner_scaler, distance_col=3):
        self.inner = inner_scaler
        self.distance_col = distance_col

    def fit_transform(self, y):
        y = y.copy()
        y[:, self.distance_col] = np.log(y[:, self.distance_col])
        return self.inner.fit_transform(y)

    def transform(self, y):
        y = y.copy()
        y[:, self.distance_col] = np.log(y[:, self.distance_col])
        return self.inner.transform(y)

    def inverse_transform(self, y):
        out = self.inner.inverse_transform(y).copy()
        out[..., self.distance_col] = np.exp(out[..., self.distance_col])
        return out


def print_target_stats(y, split_name="train", names=None):
    """Print mean, std, min, max for each target column."""
    if names is None:
        names = TARGET_NAMES
    print(f"\n  {split_name} target statistics (after scaling):")
    print(f"  {'param':<12s} {'mean':>10s} {'std':>10s} {'min':>10s} {'max':>10s}")
    for j, name in enumerate(names):
        col = y[:, j]
        print(
            f"  {name:<12s} {col.mean():10.4f} {col.std():10.4f} {col.min():10.4f} {col.max():10.4f}"
        )
    print()


def preprocess_waveforms(data, max_length=4096, length_classes=None):
    """
    Preprocesses waveforms: scales by 1e21 and ensures uniform length.

    Without length_classes every waveform is padded/truncated to max_length
    (v3 waveforms already have that length). With length_classes each waveform
    is left-padded / front-truncated to its nearest class and a ragged list is
    returned.
    """
    if length_classes:
        classes = sorted(int(c) for c in length_classes)
        processed_waveforms = []
        for waveform in data:
            waveform_scaled = waveform * 1e21
            n = len(waveform_scaled)
            target = next((c for c in classes if c >= n), classes[-1])
            if n > target:
                final_waveform = waveform_scaled[-target:]
            elif n < target:
                final_waveform = np.pad(
                    waveform_scaled, (target - n, 0), "constant",
                    constant_values=0,
                )
            else:
                final_waveform = waveform_scaled
            processed_waveforms.append(final_waveform)
        return processed_waveforms

    max_length = (max_length // 64) * 64
    processed_waveforms = []
    for waveform in data:
        waveform_scaled = waveform * 1e21
        original_length = len(waveform_scaled)
        if original_length > max_length:
            final_waveform = waveform_scaled[-max_length:]
        elif original_length < max_length:
            padding_length = max_length - original_length
            final_waveform = np.pad(
                waveform_scaled, (padding_length, 0), "constant", constant_values=0
            )
        else:
            final_waveform = waveform_scaled
        processed_waveforms.append(final_waveform)
    return processed_waveforms


def _load_data(file_path, max_length, signal_key, target_keys=None, length_classes=None):
    """
    Load waveforms and targets from an HDF5 file.

    Args:
        target_keys: List of HDF5 attribute keys to extract as targets.
                     Defaults to the legacy 4-param list.
    """
    if target_keys is None:
        target_keys = TARGET_KEYS
    waveforms_raw = []
    y_labels = []
    with h5py.File(file_path, "r") as f:
        for entry in f.keys():
            data_i = f[entry]
            row = [float(data_i.attrs[k]) for k in target_keys]
            waveform_data = np.array(data_i[signal_key])
            waveforms_raw.append(waveform_data)
            y_labels.append(row)

    y_labels = np.array(y_labels, dtype=np.float32)
    X = preprocess_waveforms(
        waveforms_raw, max_length=max_length, length_classes=length_classes
    )
    if length_classes:
        # ragged: keep as a list of float32 arrays (bucketed batching later)
        X = [np.asarray(w, dtype=np.float32) for w in X]
    else:
        X = np.array(X, dtype=np.float32)

    return X, y_labels


def Datasetnoise(file_path, max_length, target_keys=None, length_classes=None):
    """Loads noisy signal data from a specified HDF5 file."""
    return _load_data(file_path, max_length, signal_key="noisy_signal_hp", target_keys=target_keys, length_classes=length_classes)


def IDataset(file_path, max_length, target_keys=None, length_classes=None):
    """Loads clean signal data from a specified HDF5 file."""
    return _load_data(file_path, max_length, signal_key="clean_signal_hp", target_keys=target_keys, length_classes=length_classes)


def _load_data_from_index(index_path, max_length, signal_key, target_keys=None, length_classes=None):
    """
    Load waveforms and targets from a JSON index file.

    The index file contains a list of {"shard": ..., "group": ...} entries
    that reference groups inside the original sharded HDF5 files.  Reads are
    grouped by shard to minimise file open/close overhead.

    Returns the same (X, y_labels) as _load_data().
    """
    if target_keys is None:
        target_keys = TARGET_KEYS

    with open(index_path, "r") as f:
        index = json.load(f)

    entries = index["entries"]
    source_dir = index.get("source_dir", "")
    n = len(entries)

    # Pre-allocate output arrays (populated out-of-order by shard grouping)
    waveforms_raw = [None] * n
    y_labels = np.empty((n, len(target_keys)), dtype=np.float32)

    # Group reads by shard file, resolving relative paths against source_dir
    shard_to_indices = defaultdict(list)
    for i, entry in enumerate(entries):
        shard = entry["shard"]
        if not os.path.isabs(shard) and source_dir:
            shard = os.path.join(source_dir, shard)
        shard_to_indices[shard].append((i, entry["group"]))

    for shard_path, items in shard_to_indices.items():
        with h5py.File(shard_path, "r") as f:
            for i, group_name in items:
                grp = f[group_name]
                waveforms_raw[i] = np.array(grp[signal_key])
                for j, key in enumerate(target_keys):
                    y_labels[i, j] = float(grp.attrs[key])

    X = preprocess_waveforms(
        waveforms_raw, max_length=max_length, length_classes=length_classes
    )
    if length_classes:
        X = [np.asarray(w, dtype=np.float32) for w in X]
    else:
        X = np.array(X, dtype=np.float32)

    return X, y_labels


def DatasetnoiseIndex(index_path, max_length, target_keys=None, length_classes=None):
    """Loads noisy signal data from a JSON index file."""
    return _load_data_from_index(index_path, max_length, signal_key="noisy_signal_hp", target_keys=target_keys, length_classes=length_classes)


def IDatasetIndex(index_path, max_length, target_keys=None, length_classes=None):
    """Loads clean signal data from a JSON index file."""
    return _load_data_from_index(index_path, max_length, signal_key="clean_signal_hp", target_keys=target_keys, length_classes=length_classes)


# Map HDF5-based loader names to their index-based counterparts
_INDEX_LOADERS = {
    "Datasetnoise": DatasetnoiseIndex,
    "IDataset": IDatasetIndex,
}


def get_dataset(config, val_path=None, test_path=None, hyperparameter=False):
    """
    Gets and processes datasets.

    This function supports two modes:
    1. If val_path and test_path are provided, it loads them as dedicated validation
       and test sets. The main path in `config` is used for training.
    2. If val_path or test_path are None, it falls back to splitting the main
       dataset into train, validation, and test sets.
    """
    max_length = config.t_samples

    length_classes = getattr(config, "length_classes", None)
    if length_classes:
        max_length = max(length_classes)
        print(f"Variable-length mode: classes {sorted(length_classes)} samples")

    # Resolve target parameters from config
    target_params = getattr(config, "target_params", None) or DEFAULT_TARGET_PARAMS
    target_keys, logit_bounds, log_columns = get_target_config(target_params)
    print(f"Target parameters: {target_params} -> HDF5 keys: {target_keys}")

    h5_loader = globals()[config.name]

    def _pick_loader(path):
        """Return the index-based loader if path is .json, else the HDF5 loader."""
        if path.endswith(".json"):
            return _INDEX_LOADERS[config.name]
        return h5_loader

    print(f"Loading main/training data from: {config.simGWpath}")
    X_train, y_train = _pick_loader(config.simGWpath)(
        config.simGWpath, max_length, target_keys=target_keys,
        length_classes=length_classes,
    )

    if val_path and test_path:
        print(f"Loading dedicated validation set from: {val_path}")
        X_val, y_val = _pick_loader(val_path)(
            val_path, max_length, target_keys=target_keys,
            length_classes=length_classes,
        )

        print(f"Loading dedicated test set from: {test_path}")
        X_test, y_test = _pick_loader(test_path)(
            test_path, max_length, target_keys=target_keys,
            length_classes=length_classes,
        )
    else:
        print("Validation/Test path not provided. Splitting main dataset.")
        test_size = config.test_size if hasattr(config, "test_size") else 0.1
        val_ratio_from_train_val = (
            config.test_ratio
            if hasattr(config, "test_ratio")
            else 0.1 / (1.0 - test_size)
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X_train,
            y_train,
            test_size=test_size,
            random_state=config.seed,
            shuffle=True,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=val_ratio_from_train_val,
            random_state=config.seed,
            shuffle=True,
        )

    # --- Target Scaling Logic ---
    scaler_y = _build_scaler(config, logit_bounds, log_columns)

    if scaler_y:
        print("Fitting scaler on TRAINING targets and transforming all splits.")
        y_train = scaler_y.fit_transform(y_train)
        y_val = scaler_y.transform(y_val)
        y_test = scaler_y.transform(y_test)

    print_target_stats(y_train, "train", names=target_params)

    if hyperparameter:
        return X_train, X_val, y_train, y_val, scaler_y
    else:
        return X_train, X_val, X_test, y_train, y_val, y_test, scaler_y


def _build_scaler(config, logit_bounds, log_columns):
    """Build the appropriate target scaler based on config flags and target metadata."""
    if not (hasattr(config, "scale_targets") and config.scale_targets):
        return None

    print("Initializing target scaler.")

    logit_boundary = getattr(config, "logit_boundary", False)
    if logit_boundary:
        print(f"Using LogitBoundaryScaler (logit bounds: {logit_bounds}, log columns: {log_columns}).")
        return LogitBoundaryScaler(bounds=logit_bounds, log_columns=log_columns)

    if config.min_max:
        print("Using MinMaxScaler for targets.")
        return MinMaxScaler()

    if config.normalize:
        print("Using StandardScaler for targets.")
        inner_scaler = StandardScaler()
        log_dist = getattr(config, "log_distance", False)
        if log_dist and log_columns:
            print(f"Wrapping scaler with log-transform on column {log_columns[0]}.")
            return LogDistanceScaler(inner_scaler, distance_col=log_columns[0])
        return inner_scaler

    return None


def get_loaders(
    config, train, val, y_train, y_val, hyperparameter, test=None, y_test=None
):
    """
    Creates data loaders.
    """
    batch_size = config.batch_size
    num_workers = config.num_workers if hasattr(config, "num_workers") else 4
    pin_memory = config.pin_memory if hasattr(config, "pin_memory") else False
    seed = config.seed

    if getattr(config, "length_classes", None) and isinstance(train, list):
        return _get_bucketed_loaders(
            config, train, val, y_train, y_val, hyperparameter,
            test=test, y_test=y_test,
        )

    g = torch.Generator()
    g.manual_seed(seed)

    train_dataset = TensorDataset(
        torch.tensor(train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=config.shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id),
    )

    if hyperparameter:
        return train_loader, val_loader

    test_dataset = TensorDataset(
        torch.tensor(test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id),
    )

    return train_loader, val_loader, test_loader


def _bucketed_dataset_and_sampler(X, y, base_batch_size, ref_len, shuffle, seed):
    """Group a ragged split by length into a ConcatDataset + LengthBucketBatchSampler.

    The sampler works in the ConcatDataset's global index space, so every
    batch has a single length (no padding, no masks).
    """
    from torch.utils.data import ConcatDataset

    from dataset.bucket_sampler import LengthBucketBatchSampler

    lengths = np.array([len(w) for w in X])
    datasets = []
    global_lengths = []
    for L in sorted(set(lengths.tolist())):
        idx = np.flatnonzero(lengths == L)
        Xc = np.stack([X[i] for i in idx]).astype(np.float32)
        yc = np.asarray(y)[idx].astype(np.float32)
        datasets.append(
            TensorDataset(torch.from_numpy(Xc), torch.from_numpy(yc))
        )
        global_lengths.extend([L] * len(idx))
    dataset = ConcatDataset(datasets)
    sampler = LengthBucketBatchSampler(
        global_lengths, base_batch_size, ref_len=ref_len, shuffle=shuffle,
        seed=seed,
    )
    n_per_class = {L: int((lengths == L).sum()) for L in sorted(set(lengths.tolist()))}
    print(f"  bucketed split: {n_per_class} samples/class, "
          f"batch sizes {sampler.class_batch_size}, {len(sampler)} batches")
    return dataset, sampler


def _get_bucketed_loaders(
    config, train, val, y_train, y_val, hyperparameter, test=None, y_test=None
):
    """Length-homogeneous loaders; config.batch_size applies to the shortest class.

    With batch_sampler, DataLoader does not accept batch_size/shuffle/
    drop_last/sampler arguments.
    """
    num_workers = config.num_workers if hasattr(config, "num_workers") else 4
    pin_memory = config.pin_memory if hasattr(config, "pin_memory") else False
    ref_len = min(config.length_classes)

    loaders = []
    splits = [(train, y_train, config.shuffle), (val, y_val, False)]
    if not hyperparameter:
        splits.append((test, y_test, False))
    for X, y, shuffle in splits:
        ds, sampler = _bucketed_dataset_and_sampler(
            X, y, config.batch_size, ref_len, shuffle, config.seed
        )
        loaders.append(
            DataLoader(
                ds,
                batch_sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        )
    return tuple(loaders)

    # ------------------------------------------------------------------------------------------------------
    # Pretraining logic


def create_geometric_segment_mask_batch(
    waveforms_batch, padding_masks_batch, masking_ratio, mask_segment_mean_len
):
    """
    Creates a batch of dynamically masked waveforms and their corresponding loss masks.
    """
    B, L = waveforms_batch.shape
    device = waveforms_batch.device

    # Calculate probabilities for geometric distribution
    if 0 < masking_ratio < 1:
        mean_unmasked_len = (
            (1.0 - masking_ratio) / masking_ratio
        ) * mask_segment_mean_len
    else:
        mean_unmasked_len = float("inf") if masking_ratio == 0 else 0

    p_mask = 1.0 / mask_segment_mean_len if mask_segment_mean_len > 0 else 1.0
    p_unmask = (
        1.0 / mean_unmasked_len
        if mean_unmasked_len > 0 and mean_unmasked_len != float("inf")
        else 0.0
    )

    keep_mask_batch = torch.zeros(B, L, dtype=torch.bool, device=device)
    loss_mask_batch = torch.zeros(B, L, dtype=torch.bool, device=device)

    for i in range(B):
        current_pos = 0
        is_unmasked_segment = random.random() > masking_ratio
        while current_pos < L:
            p = p_unmask if is_unmasked_segment else p_mask
            segment_len = int(np.random.geometric(p)) if p > 0 else L - current_pos
            segment_len = max(1, segment_len)
            end_pos = min(current_pos + segment_len, L)

            if is_unmasked_segment:
                keep_mask_batch[i, current_pos:end_pos] = True
            else:
                # Only apply loss to parts that are not padding
                valid_in_segment = padding_masks_batch[i, current_pos:end_pos]
                loss_mask_batch[i, current_pos:end_pos][valid_in_segment] = True

            current_pos = end_pos
            is_unmasked_segment = not is_unmasked_segment

    masked_waveforms_batch = waveforms_batch * keep_mask_batch.float()
    return masked_waveforms_batch, loss_mask_batch


def collate_fn_masking(batch, masking_ratio, mask_segment_mean_len):
    """
    The collate function that applies dynamic masking to a batch.
    """
    waveforms = torch.stack([item[0] for item in batch])
    padding_masks = torch.stack([item[1] for item in batch])
    masked_waveforms, loss_masks = create_geometric_segment_mask_batch(
        waveforms, padding_masks, masking_ratio, mask_segment_mean_len
    )
    return waveforms, masked_waveforms, padding_masks, loss_masks


def get_pretraining_dataloaders(
    train_file_path,
    val_file_path,
    batch_size,
    masking_ratio,
    mask_segment_mean_len,
    max_length=16384,
    num_workers=0,
    seed=42,
    lazy_loading=False,
    lazy_data_root="",
    length_classes=None,
):
    """
    Creates and returns the training and validation DataLoaders for the pre-training task.

    Supports both HDF5 files and JSON index files. When lazy_loading is True,
    waveforms are read from disk on-demand instead of being loaded into RAM.

    Args:
        train_file_path (str): Path to the HDF5 or JSON index file for training.
        val_file_path (str): Path to the HDF5 or JSON index file for validation.
        batch_size (int): The number of samples per batch.
        masking_ratio (float): The proportion of each waveform to be masked.
        mask_segment_mean_len (int): The average length of a masked segment.
        max_length (int): The sequence length to pad or truncate waveforms to.
        num_workers (int): The number of subprocesses to use for data loading.
        seed (int): Random seed for the DataLoader's shuffle generator.
        lazy_loading (bool): If True, read waveforms from disk on-demand.
        lazy_data_root (str): Override base path for resolving shard paths in JSON index files.

    Returns:
        Tuple[DataLoader, DataLoader]: A tuple containing the training and validation DataLoaders.
    """
    if length_classes:
        raise NotImplementedError(
            "Masked pretraining does not support length_classes. Use "
            "fixed-length data or drop length_classes from the config."
        )

    if lazy_loading:
        from dataset.lazy_dataset import LazyHDF5Dataset

        class LazyPretrainDataset(torch.utils.data.Dataset):
            """Wraps LazyHDF5Dataset to return (waveform, padding_mask) for pretraining."""

            def __init__(self, file_path, max_len, data_root):
                self._lazy = LazyHDF5Dataset(
                    file_path, max_len, "noisy_signal_hp", data_root=data_root
                )

            def __len__(self):
                return len(self._lazy)

            def __getitem__(self, idx):
                waveform = torch.from_numpy(self._lazy._read_waveform(idx))
                padding_mask = torch.ones(len(waveform), dtype=torch.bool)
                return waveform, padding_mask

        train_dataset = LazyPretrainDataset(train_file_path, max_length, lazy_data_root)
        val_dataset = LazyPretrainDataset(val_file_path, max_length, lazy_data_root)
        print(
            f"Lazy pretraining data: {len(train_dataset)} training, {len(val_dataset)} validation samples."
        )
    else:
        # Eager loading: pick the right loader based on file extension
        def _load_waveforms(file_path, max_len):
            if file_path.endswith(".json"):
                X, _ = _load_data_from_index(file_path, max_len, "noisy_signal_hp")
            else:
                X, _ = _load_data(file_path, max_len, "noisy_signal_hp")
            return X

        X_train = _load_waveforms(train_file_path, max_length)
        X_val = _load_waveforms(val_file_path, max_length)
        print(
            f"Data loaded: {len(X_train)} training samples, {len(X_val)} validation samples."
        )

        # Pretraining uses all-True padding masks (v3 data is fixed-length)
        M_train = np.ones((len(X_train), X_train.shape[1]), dtype=bool)
        M_val = np.ones((len(X_val), X_val.shape[1]), dtype=bool)

        train_dataset = TensorDataset(
            torch.from_numpy(X_train), torch.from_numpy(M_train)
        )
        val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(M_val))

    collate_with_masking = partial(
        collate_fn_masking,
        masking_ratio=masking_ratio,
        mask_segment_mean_len=mask_segment_mean_len,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_with_masking,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_with_masking,
        num_workers=num_workers,
    )

    print("Pre-training DataLoaders created successfully.")
    return train_loader, val_loader


# ===========================================================================
# Contrastive pretraining dataloaders (stage 2)
# ===========================================================================


def collate_fn_contrastive(batch):
    """
    Collate function for contrastive pretraining.

    Receives (clean_wf, noise_wf, padding_mask) tuples. Creates two views
    of each injection: view1 uses the original noise, view2 uses noise
    shuffled from another sample in the batch.

    Returns:
        (view1, view2, padding_mask) where each view is [B, L].
    """
    clean = torch.stack([item[0] for item in batch])
    noise = torch.stack([item[1] for item in batch])
    padding = torch.stack([item[2] for item in batch])

    view1 = clean + noise
    # Shuffle noise within the batch to create a second view
    perm = torch.randperm(clean.shape[0])
    view2 = clean + noise[perm]

    return view1, view2, padding


def get_contrastive_dataloaders(
    train_file_path,
    val_file_path,
    batch_size,
    max_length=16384,
    num_workers=0,
    seed=42,
    lazy_loading=False,
    lazy_data_root="",
    length_classes=None,
):
    if length_classes:
        raise NotImplementedError(
            "Contrastive pretraining does not support variable-length "
            "(length_classes) data - fixed-length only."
        )
    """
    Creates DataLoaders for contrastive pretraining (stage 2).

    Each sample provides clean_signal_hp and noise_signal separately.
    The collate function combines them into two views with different noise.

    Args:
        train_file_path: Path to training HDF5 or JSON index file.
        val_file_path: Path to validation HDF5 or JSON index file.
        batch_size: Number of samples per batch.
        max_length: Sequence length to pad/truncate to.
        num_workers: Dataloader workers.
        seed: Random seed for shuffling.
        lazy_loading: If True, read waveforms from disk on-demand.
        lazy_data_root: Override base path for shard resolution.

    Returns:
        (train_loader, val_loader)
    """

    if lazy_loading:
        from dataset.lazy_dataset import LazyHDF5Dataset

        class LazyContrastiveDataset(torch.utils.data.Dataset):
            """Loads clean signal and noise separately for contrastive views."""

            def __init__(self, file_path, max_len, data_root):
                self._clean = LazyHDF5Dataset(
                    file_path, max_len, "clean_signal_hp", data_root=data_root
                )
                self._noise = LazyHDF5Dataset(
                    file_path, max_len, "noise_signal", data_root=data_root
                )

            def __len__(self):
                return len(self._clean)

            def __getitem__(self, idx):
                clean_wf = torch.from_numpy(self._clean._read_waveform(idx))
                noise_wf = torch.from_numpy(self._noise._read_waveform(idx))
                padding_mask = torch.ones(len(clean_wf), dtype=torch.bool)
                return clean_wf, noise_wf, padding_mask

        train_dataset = LazyContrastiveDataset(
            train_file_path, max_length, lazy_data_root
        )
        val_dataset = LazyContrastiveDataset(val_file_path, max_length, lazy_data_root)
        print(
            f"Lazy contrastive data: {len(train_dataset)} training, "
            f"{len(val_dataset)} validation samples."
        )
    else:
        # Eager loading: load both clean and noise into RAM
        def _load_signals(file_path, max_len):
            if file_path.endswith(".json"):
                X_clean, _ = _load_data_from_index(
                    file_path, max_len, "clean_signal_hp"
                )
                X_noise, _ = _load_data_from_index(file_path, max_len, "noise_signal")
            else:
                X_clean, _ = _load_data(file_path, max_len, "clean_signal_hp")
                X_noise, _ = _load_data(file_path, max_len, "noise_signal")
            return X_clean, X_noise

        X_train_clean, X_train_noise = _load_signals(train_file_path, max_length)
        X_val_clean, X_val_noise = _load_signals(val_file_path, max_length)
        print(
            f"Contrastive data loaded: {len(X_train_clean)} training, "
            f"{len(X_val_clean)} validation samples."
        )

        M_train = np.ones((len(X_train_clean), X_train_clean.shape[1]), dtype=bool)
        M_val = np.ones((len(X_val_clean), X_val_clean.shape[1]), dtype=bool)

        train_dataset = TensorDataset(
            torch.from_numpy(X_train_clean),
            torch.from_numpy(X_train_noise),
            torch.from_numpy(M_train),
        )
        val_dataset = TensorDataset(
            torch.from_numpy(X_val_clean),
            torch.from_numpy(X_val_noise),
            torch.from_numpy(M_val),
        )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_fn_contrastive,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_contrastive,
        num_workers=num_workers,
    )

    print("Contrastive DataLoaders created successfully.")
    return train_loader, val_loader
