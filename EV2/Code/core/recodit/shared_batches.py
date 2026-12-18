"""Shared finite-batch rank certificates and memoized ordinary COCO evaluation."""
from dataclasses import dataclass

import numpy as np

from .certification import Order, RECALL
from .scoring import hits


def make_ranks(scores, batches):
    """Count protected predecessors and strictly higher reference-only entries."""
    from .contract import exact64
    scores=exact64(scores)
    from .contract import check,extent
    batches=tuple(map(exact64,batches))
    check(scores.ndim==2 and np.isfinite(scores).all() and len(batches)>0 and all(np.isfinite(b).all() and np.size(b)>0 for b in batches),'score or reference')
    extent(scores.size,scores.size+sum(np.size(b) for b in batches))
    rank = np.empty(scores.size, dtype=np.int32)
    rank[np.argsort(-scores.ravel(), kind='stable')] = np.arange(scores.size)
    counts = []
    for batch in batches:
        sorted_batch = np.sort(np.asarray(batch, dtype=np.float64).ravel())
        count = sorted_batch.size - np.searchsorted(sorted_batch, scores, side='right')
        counts.append(count.astype(np.int32))
    return rank.reshape(scores.shape), np.stack(counts)


def budget_max(rows, budget):
    """Exact maximum sum of up to budget entries in the last dimension."""
    if not isinstance(budget,(int,np.integer)) or not 0<=budget<=rows.shape[-1]:raise ValueError('invalid batch budget')
    if budget == 0:
        return np.zeros(rows.shape[:-1], dtype=np.int64)
    positives = np.maximum(rows, 0)
    last = positives.shape[-1] - budget
    return np.partition(positives, last, axis=-1)[..., last:].sum(axis=-1)


@dataclass
class SharedBatchOrder:
    marginal: Order
    rank: np.ndarray
    shifts: np.ndarray
    budget: int

    @property
    def original(self):
        return self.marginal.original

    def precedes(self, a, b):
        delta = self.rank[a] - self.rank[b]
        extra = self.shifts[a] - self.shifts[b]
        high = delta + budget_max(extra, self.budget)
        return (high < 0) | ((high == 0) & (a < b))

    def positions(self, certain, possible):
        # Existing interval predecessor count is a safe fallback.
        return self.marginal.positions(certain, possible)


def ap_from_labels(labels, positives):
    """Sample the COCO precision envelope, using only TP positions."""
    values = []
    for row in labels:
        pos = np.flatnonzero(row)
        tp = np.arange(1, len(pos) + 1)
        precision = np.maximum.accumulate((tp / (pos + 1))[::-1])[::-1]
        take = np.searchsorted(tp / positives, RECALL)
        values.append(100 * precision[take[take < len(pos)]].sum() / len(RECALL))
    return float(np.mean(values))


class ProfileReplay:
    """Share local matching for identical eligible subsequences of the top cap."""

    def __init__(self, overlaps, lib, cap=100):
        self.overlaps = overlaps
        self.library = lib
        self.cap = cap
        self.gt_count = sum(ov.shape[1] for ov in overlaps)
        if not self.gt_count:
            raise ValueError('no eligible GT in the evaluation roster')
        self.eligible = [np.any(ov >= .5, axis=1) for ov in overlaps]
        self.cache = [{} for _ in overlaps]
        self.visits = 0
        self.nonempty_visits = 0
        self.matching_calls = 0

    def evaluate(self, rank):
        selection = np.argsort(rank, axis=1, kind='stable')[:, :self.cap]
        columns = []
        self.visits += len(selection)
        for row, candidate, cover, cache in zip(
                self.overlaps, selection, self.eligible, self.cache, strict=True):
            relevant = cover[candidate]
            chosen = candidate[relevant]
            column = np.zeros((10,len(candidate)), dtype=np.int8)
            if chosen.size:
                self.nonempty_visits += 1
                key = chosen.tobytes()
                if key not in cache:
                    self.matching_calls += 1
                    cache[key] = hits(row[chosen], self.library)
                column[:, relevant] = cache[key]
            columns.append(column)
        keys = np.take_along_axis(rank, selection, axis=1).ravel()
        pooled = np.argsort(keys, kind='stable')
        return ap_from_labels(np.concatenate(columns, axis=1)[:,pooled],self.gt_count)
