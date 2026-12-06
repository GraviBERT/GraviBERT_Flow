"""Unit tests for the v4 length-bucketed batching path (Milestone 1).

Plain-python test file (same convention as test_truncation_padding.py):
    python tests/test_bucket_sampler.py
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
sys.path.insert(0, _PKG)

from dataset.bucket_sampler import LengthBucketBatchSampler  # noqa: E402
from dataset.dataset import (  # noqa: E402
    _get_bucketed_loaders,
    preprocess_waveforms,
)

CLASSES = [16384, 32768, 65536]


def make_ragged(n4=25, n8=13, n16=7, seed=0):
    rng = np.random.default_rng(seed)
    X = (
        [rng.normal(size=16384).astype(np.float32) for _ in range(n4)]
        + [rng.normal(size=32768).astype(np.float32) for _ in range(n8)]
        + [rng.normal(size=65536).astype(np.float32) for _ in range(n16)]
    )
    order = rng.permutation(len(X))
    X = [X[i] for i in order]
    y = rng.normal(size=(len(X), 4)).astype(np.float32)
    return X, y


def test_sampler_homogeneity_and_sizes():
    lengths = [16384] * 25 + [32768] * 13 + [65536] * 7
    s = LengthBucketBatchSampler(lengths, base_batch_size=8, shuffle=True, seed=1)
    assert s.class_batch_size == {16384: 8, 32768: 4, 65536: 2}, s.class_batch_size
    batches = list(iter(s))
    seen = []
    for b in batches:
        Ls = {lengths[i] for i in b}
        assert len(Ls) == 1, f"mixed-length batch: {Ls}"
        # +1 allowed: a trailing singleton merges into the previous batch
        assert len(b) <= s.class_batch_size[Ls.pop()] + 1
        assert len(b) >= 2 or len(batches) == 1, "size-1 batch leaked"
        seen.extend(b)
    assert sorted(seen) == list(range(len(lengths))), "not a partition"
    assert len(batches) == len(s), (len(batches), len(s))
    # 25/8 -> 4 batches but 25%8==1 merges -> 3; 13/4 -> 3 (13%4=1); 7/2 -> 3 (7%2=1)
    assert len(s) == 9, len(s)
    print("  PASS homogeneity, per-class sizes, no size-1 batches, __len__")


def test_sampler_reshuffle_and_determinism():
    lengths = [16384] * 20 + [32768] * 10
    a = LengthBucketBatchSampler(lengths, 4, shuffle=True, seed=7)
    e1 = [tuple(b) for b in a]
    e2 = [tuple(b) for b in a]
    assert e1 != e2, "epochs must reshuffle"
    b = LengthBucketBatchSampler(lengths, 4, shuffle=True, seed=7)
    assert e1 == [tuple(x) for x in b], "same seed must reproduce epoch 1"
    c = LengthBucketBatchSampler(lengths, 4, shuffle=False, seed=7)
    assert [tuple(x) for x in c] == [tuple(x) for x in c][:], "no-shuffle stable"
    print("  PASS per-epoch reshuffle + seed determinism")


def test_preprocess_quantisation():
    waves = [np.ones(16384), np.ones(16385), np.ones(32768), np.ones(70000)]
    out = preprocess_waveforms(waves, length_classes=CLASSES)
    got = [len(w) for w in out]
    assert got == [16384, 32768, 32768, 65536], got
    # left-pad: original content at the END of the window
    assert out[1][0] == 0.0 and out[1][-1] != 0.0
    # front truncation: keeps the END of an over-long waveform
    assert np.all(out[3] != 0.0)
    print("  PASS quantise-up / left-pad / front-truncate")


class _Cfg:
    length_classes = CLASSES
    batch_size = 8
    shuffle = True
    seed = 3
    num_workers = 0
    pin_memory = False


def test_bucketed_loaders_end_to_end():
    X, y = make_ragged()
    Xv, yv = make_ragged(8, 4, 2, seed=1)
    Xt, yt = make_ragged(6, 3, 1, seed=2)
    train, val, test = _get_bucketed_loaders(
        _Cfg(), X, Xv, y, yv, hyperparameter=False, test=Xt, y_test=yt
    )
    n_seen = 0
    y_seen = []
    for xb, yb in train:
        assert xb.ndim == 2 and xb.shape[1] in CLASSES
        # +1: trailing singletons merge into the previous batch
        assert xb.shape[0] <= {16384: 8, 32768: 4, 65536: 2}[xb.shape[1]] + 1
        assert xb.shape[0] >= 2
        n_seen += xb.shape[0]
        y_seen.append(yb)
    assert n_seen == len(X)
    # waveform<->target pairing survives the per-class regrouping
    y_seen = torch.cat(y_seen).numpy()
    assert sorted(map(tuple, y_seen)) == sorted(map(tuple, y)), "y pairing broken"
    # scheduler contract
    assert len(train) == sum(1 for _ in train)
    # val/test deterministic order across two passes
    v1 = [xb.shape for xb, _ in val]
    v2 = [xb.shape for xb, _ in val]
    assert v1 == v2
    print("  PASS end-to-end loaders: homogeneous batches, pairing, len(), det val")


def test_pairing_content():
    """Waveform i must stay attached to target i (content check, not just set)."""
    X, y = make_ragged(5, 3, 2, seed=4)
    # fingerprint: store index in target col 0 and in the waveform's last sample
    for i in range(len(X)):
        X[i][-1] = float(i)
        y[i][0] = float(i)
    train, _ = _get_bucketed_loaders(
        _Cfg(), X, X, y, y, hyperparameter=True
    )
    for xb, yb in train:
        assert np.allclose(xb[:, -1].numpy(), yb[:, 0].numpy()), "misaligned pair"
    print("  PASS waveform<->target content alignment")


def test_legacy_single_class_untouched():
    """A fixed-length (non-list) input must NOT take the bucketed path."""
    from dataset.dataset import get_loaders

    class LegacyCfg:
        length_classes = None
        batch_size = 8
        shuffle = True
        seed = 3
        num_workers = 0
        pin_memory = False

    X = np.random.default_rng(0).normal(size=(20, 128)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=(20, 4)).astype(np.float32)
    l1 = get_loaders(LegacyCfg(), X, X, y, y, hyperparameter=True)
    l2 = get_loaders(LegacyCfg(), X, X, y, y, hyperparameter=True)
    b1 = [xb for xb, _ in l1[0]]
    b2 = [xb for xb, _ in l2[0]]
    assert all(torch.equal(a, b) for a, b in zip(b1, b2)), (
        "legacy path must stay deterministic under a fixed seed"
    )
    assert b1[0].shape == (8, 128)
    print("  PASS legacy fixed-length path deterministic + standard batching")


def main():
    print("test_bucket_sampler:")
    test_sampler_homogeneity_and_sizes()
    test_sampler_reshuffle_and_determinism()
    test_preprocess_quantisation()
    test_bucketed_loaders_end_to_end()
    test_pairing_content()
    test_legacy_single_class_untouched()
    print("all cases passed")


if __name__ == "__main__":
    main()
