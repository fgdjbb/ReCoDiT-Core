"""Retain every candidate that can enter the cap under within-origin order invariance."""
import numpy as np

from .shared_batches import ProfileReplay


class CompactReplay:
    """Use a stable per-image superset of selected candidates for exact replay."""

    def __init__(self, base, shifts, source, overlaps, lib, cap=100):
        from .contract import arm_check
        arm_check((base,shifts,source),overlaps,tuple(range(len(shifts))),len(shifts),(),min(cap,base.shape[1]))
        base,shifts=base.astype(np.int64),shifts.astype(np.int64)
        if shifts.shape[1:] != base.shape or source.shape != base.shape:
            raise ValueError('rank, shift and origin arrays must share the evaluation roster')
        cap = min(cap, base.shape[1])
        kept = []
        for row_rank, donor, contributions in zip(base, source, shifts.transpose(1, 2, 0), strict=True):
            ids = []
            for origin in (False, True):
                indices = np.flatnonzero(donor == origin)
                order = indices[np.argsort(row_rank[indices], kind='stable')]
                if (np.diff(contributions[order], axis=0) < 0).any():
                    raise ValueError('a reference batch violates within-origin order invariance')
                ids.extend(order[:cap])
            kept.append(np.sort(ids))
        max_kept = max(map(len, kept))
        # Pad shorter rows with dominated original candidates. Their original
        # identities and ties survive, and none can enter the cap.
        all_ids = np.arange(base.shape[1])
        kept = [np.sort(np.r_[row, np.setdiff1d(all_ids, row, assume_unique=True)[:max_kept-len(row)]])
                if len(row) < max_kept else row for row in kept]
        ids = np.stack(kept)
        self.width = ids.shape[1]
        self.base = np.take_along_axis(base, ids, axis=1)
        self.shifts = np.ascontiguousarray(np.take_along_axis(shifts, ids[None], axis=2))
        self.scorer = ProfileReplay([ov[row] for ov, row in zip(overlaps, ids, strict=True)], lib, cap)

    def evaluate(self, choice):
        keys = self.base + self.shifts[list(choice)].sum(axis=0)
        return self.scorer.evaluate(keys)
