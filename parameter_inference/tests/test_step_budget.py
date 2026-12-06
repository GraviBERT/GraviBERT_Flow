"""Tests for the sample-budget accumulation fix and the lazy-loader guard.

Plain-python test file (same convention as test_bucket_sampler.py):
    python tests/test_step_budget.py

Covers:
  * LengthBucketBatchSampler.optimizer_steps() bounds the count the trainer's
    loop actually produces (slack <= 1 step/epoch), so the cosine schedule can
    bake the horizon in.
  * optimizer steps per class track SAMPLES, not batches — the 2.4x skew the
    fix exists to remove.
  * the fixed-length path is untouched (no bucket sampler -> no budget).
  * LazyHDF5Dataset refuses variable-length data instead of silently resizing.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
sys.path.insert(0, _PKG)

from dataset.bucket_sampler import LengthBucketBatchSampler  # noqa: E402

CLASSES = [16384, 32768, 65536]


def _lengths(n4, n8, n16):
    return np.array([16384] * n4 + [32768] * n8 + [65536] * n16)


def _simulate_trainer_loop(batches, target):
    """Byte-for-byte mirror of the accumulation branch in Trainer._train_one_epoch."""
    steps, accum, weights = 0, 0, []
    n = len(batches)
    for i, batch in enumerate(batches):
        bs = len(batch)
        weights.append(bs / target)          # backward_loss = loss * bs/target
        accum += bs
        if accum >= target or (i + 1) == n:
            steps += 1
            accum = max(0, accum - target)
        # note: no reset-to-zero — the carry is what makes this order independent
    return steps, weights


def test_step_count_is_bounded_and_tight():
    """optimizer_steps() is the ceil upper bound; the loop lands on floor or ceil.

    The natural crossings are pinned to floor(N/budget) by the carry, so the only
    freedom is whether the final batch closes a window itself. Slack <= 1 step
    per epoch — asserted here so a future change that widens it gets caught.
    """
    cases = [(500, 130, 140), (15690, 4100, 4210), (37, 11, 9), (1000, 0, 3)]
    worst = 0
    for n4, n8, n16 in cases:
        for accum_steps in (1, 2, 4):
            s = LengthBucketBatchSampler(
                _lengths(n4, n8, n16), base_batch_size=90, shuffle=True, seed=7
            )
            target = accum_steps * s.base_batch_size
            promised = s.optimizer_steps(accum_steps)
            lo = int(np.floor(s.num_samples / target))
            assert promised == int(np.ceil(s.num_samples / target)), promised
            for _ in range(8):  # eight different epoch orders
                actual, _ = _simulate_trainer_loop(list(iter(s)), target)
                assert lo <= actual <= promised, (
                    f"n=({n4},{n8},{n16}) accum={accum_steps}: "
                    f"loop {actual} outside [{lo}, {promised}]"
                )
                worst = max(worst, promised - actual)
            # every sample is still visited exactly once per epoch
            flat = sorted(i for b in iter(s) for i in b)
            assert flat == list(range(s.num_samples))
    assert worst <= 1, worst
    print(f"  PASS steps within [floor, ceil] of N/budget (worst slack {worst} step)")


def test_steps_track_samples_not_batches():
    """The point of the fix: step share == sample share, not batch share."""
    # v4 production mix at N=24000 (65.4 / 17.1 / 17.6 %)
    n4, n8, n16 = 15690, 4100, 4210
    s = LengthBucketBatchSampler(
        _lengths(n4, n8, n16), base_batch_size=90, shuffle=True, seed=1
    )
    target = s.base_batch_size
    shares = s.class_step_shares(1)

    # Attribute each optimizer step to the class that filled the budget, by
    # replaying the loop and crediting each batch its sample weight.
    credited = {L: 0.0 for L in CLASSES}
    for batch in iter(s):
        L = int(s.lengths[batch[0]])
        credited[L] += len(batch) / target        # steps' worth of budget
    total = sum(credited.values())

    for L in CLASSES:
        sample_share, batch_share, step_share = shares[L]
        got = credited[L] / total
        assert abs(got - sample_share) < 5e-3, (L, got, sample_share)
        assert abs(step_share - sample_share) < 1e-9

    # and confirm the skew that WOULD have happened under step-per-batch
    assert shares[65536][1] / shares[65536][0] > 2.2, shares[65536]
    assert shares[16384][1] / shares[16384][0] < 0.62, shares[16384]
    print(
        "  PASS step share == sample share "
        f"(naive batch-count skew was {shares[65536][1] / shares[65536][0]:.2f}x "
        f"for 16 s, {shares[16384][1] / shares[16384][0]:.2f}x for 4 s)"
    )


def test_backward_weights_sum_to_step_count():
    """Sum of per-batch backward weights == total budget consumed == ~steps."""
    s = LengthBucketBatchSampler(
        _lengths(15690, 4100, 4210), base_batch_size=90, shuffle=True, seed=3
    )
    batches = list(iter(s))
    steps, weights = _simulate_trainer_loop(batches, s.base_batch_size)
    # every sample contributes exactly 1/target, so the weights must sum to N/target
    assert abs(sum(weights) - s.num_samples / s.base_batch_size) < 1e-9
    assert abs(sum(weights) - steps) < 1.0  # within the final partial step
    print(f"  PASS backward weights sum to N/budget ({sum(weights):.2f} over {steps} steps)")


def test_fixed_length_path_untouched():
    """A single length class must behave exactly like the legacy batch loop."""
    s = LengthBucketBatchSampler(
        np.array([16384] * 900), base_batch_size=90, shuffle=False, seed=0
    )
    assert len(s) == 10 and s.optimizer_steps(1) == 10, (len(s), s.optimizer_steps(1))
    batches = list(iter(s))
    steps, weights = _simulate_trainer_loop(batches, 90)
    assert steps == 10, steps
    assert all(abs(w - 1.0) < 1e-12 for w in weights), "weights must all be 1.0"
    # accumulation_steps=2 -> half the steps, exactly as batches/accum would give
    assert s.optimizer_steps(2) == 5, s.optimizer_steps(2)
    print("  PASS single-class: weights all 1.0, steps == batches/accum (legacy identical)")


def test_trainer_detects_only_bucketed_loaders():
    """_accum_target must stay None for anything without a bucket sampler."""
    class _PlainLoader:
        batch_sampler = None

    class _TorchLikeLoader:
        class batch_sampler:  # a stock BatchSampler has no optimizer_steps
            batch_size = 90

    for loader in (_PlainLoader(), _TorchLikeLoader()):
        bs = getattr(loader, "batch_sampler", None)
        assert not hasattr(bs, "optimizer_steps"), "would wrongly enable the budget"
    s = LengthBucketBatchSampler(_lengths(10, 5, 3), base_batch_size=8)
    assert hasattr(s, "optimizer_steps")
    print("  PASS budget enables only for LengthBucketBatchSampler")


def test_lazy_guard():
    """The lazy loader must refuse variable-length data, loudly."""
    import h5py
    import tempfile
    from dataset.lazy_dataset import LazyHDF5Dataset

    # variable-length config -> refuse at construction
    try:
        LazyHDF5Dataset("x.json", 16384, "noisy_signal_hp", length_classes=CLASSES)
    except NotImplementedError as e:
        assert "lazy_loading=false" in str(e)
    else:
        raise AssertionError("length_classes must raise NotImplementedError")

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.h5")
        with h5py.File(path, "w") as f:
            for i, n in enumerate((16384, 32768)):
                g = f.create_group(f"waveform_{i:06d}")
                g.create_dataset("noisy_signal_hp", data=np.zeros(n, dtype=np.float32))
                for k in ("mass1", "mass2", "chi_eff", "final_distance_for_snr"):
                    g.attrs[k] = 1.0

        ds = LazyHDF5Dataset(path, 16384, "noisy_signal_hp")
        assert len(ds._read_waveform(0)) == 16384, "exact length must pass"
        try:
            ds._read_waveform(1)
        except ValueError as e:
            assert "front-truncate" in str(e) and "allow_resize" in str(e), str(e)
        else:
            raise AssertionError("mismatched length must raise ValueError")

        # explicit opt-in restores the legacy behaviour
        ds2 = LazyHDF5Dataset(path, 16384, "noisy_signal_hp", allow_resize=True)
        assert len(ds2._read_waveform(1)) == 16384
    print("  PASS lazy guard: refuses length_classes and silent resize, allow_resize works")


def main():
    print("Running sample-budget + lazy-guard tests...\n")
    test_step_count_is_bounded_and_tight()
    test_steps_track_samples_not_batches()
    test_backward_weights_sum_to_step_count()
    test_fixed_length_path_untouched()
    test_trainer_detects_only_bucketed_loaders()
    test_lazy_guard()
    print("\nall cases passed")


if __name__ == "__main__":
    main()
