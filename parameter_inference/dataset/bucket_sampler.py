"""Length-bucketed batch sampler for variable-length training.

Every batch contains samples of a single length class (no padding, no
attention masks); per-class batch sizes scale inversely with length. The
trainer accumulates gradients against a sample budget, and
``optimizer_steps()`` reports the resulting per-epoch step count.
"""

import math

import numpy as np
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler):
    """Yields batches of indices, each batch drawn from one length class.

    Args:
        lengths: per-sample window lengths (list/array, one entry per dataset
            index — the GLOBAL index space of the underlying ConcatDataset).
        base_batch_size: batch size for the reference (shortest) class.
        ref_len: reference length (defaults to min(lengths)); a class of
            length L gets ``max(1, int(base_batch_size * ref_len / L))``.
        shuffle: shuffle within classes and interleave batches randomly.
            The RNG advances on every ``__iter__`` call, so each epoch gets a
            fresh order while the whole sequence stays reproducible per seed.
        seed: base seed for the per-epoch RNG.
        drop_last: drop the trailing incomplete batch of each class.
    """

    def __init__(self, lengths, base_batch_size, ref_len=None, shuffle=True,
                 seed=42, drop_last=False):
        self.lengths = np.asarray(lengths)
        if self.lengths.ndim != 1 or len(self.lengths) == 0:
            raise ValueError("lengths must be a non-empty 1D sequence")
        self.base_batch_size = int(base_batch_size)
        self.ref_len = int(ref_len) if ref_len is not None else int(self.lengths.min())
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

        self.class_indices = {}
        self.class_batch_size = {}
        for length in sorted(set(self.lengths.tolist())):
            idx = np.flatnonzero(self.lengths == length)
            self.class_indices[length] = idx
            self.class_batch_size[length] = max(
                1, int(self.base_batch_size * self.ref_len / length)
            )

    def _batches_for(self, length, order):
        bs = self.class_batch_size[length]
        n = len(order)
        stop = (n // bs) * bs if self.drop_last else n
        batches = [order[i:i + bs] for i in range(0, stop, bs) if len(order[i:i + bs])]
        # never emit a size-1 batch: the flow's BatchNorm needs >=2 samples
        # for a variance in train mode (size-1 -> NaN loss). Merge a trailing
        # singleton into the previous batch of the same class.
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = np.concatenate([batches[-2], batches[-1]])
            batches.pop()
        return batches

    def __iter__(self):
        # advance the RNG every epoch (DataLoader calls __iter__ per epoch)
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        all_batches = []
        for length, idx in self.class_indices.items():
            order = idx.copy()
            if self.shuffle:
                rng.shuffle(order)
            all_batches.extend(self._batches_for(length, order))
        if self.shuffle:
            rng.shuffle(all_batches)
        for batch in all_batches:
            yield batch.tolist()

    @property
    def num_samples(self):
        """Total samples across all classes (batches cover every index once)."""
        return int(self.lengths.shape[0])

    def optimizer_steps(self, accumulation_steps=1):
        """Optimizer steps per epoch under sample-budget accumulation.

        Returns the ``ceil`` upper bound; the realised count can be one lower
        depending on the shuffle.
        """
        budget = max(1, int(accumulation_steps) * self.base_batch_size)
        return int(math.ceil(self.num_samples / budget))

    def class_step_shares(self, accumulation_steps=1):
        """Diagnostic: {length: (sample_share, batch_share, step_share)}.

        ``batch_share`` is what a naive step-per-batch loop would have given each
        class; ``step_share`` is what the sample budget actually gives it (equal
        to the sample share by construction).
        """
        n_total = self.num_samples
        batches = {L: len(self._batches_for(L, idx))
                   for L, idx in self.class_indices.items()}
        b_total = sum(batches.values()) or 1
        out = {}
        for L, idx in self.class_indices.items():
            share = len(idx) / n_total
            out[int(L)] = (share, batches[L] / b_total, share)
        return out

    def __len__(self):
        # deterministic: used by the cosine scheduler via len(train_loader)
        total = 0
        for length, idx in self.class_indices.items():
            bs = self.class_batch_size[length]
            n = len(idx)
            if self.drop_last:
                count = n // bs
            else:
                count = (n + bs - 1) // bs
                # trailing singleton merges into the previous batch
                if count > 1 and n % bs == 1:
                    count -= 1
            total += count
        return total
