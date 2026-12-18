"""Sufficient ordinary-COCO AP invariance using fixed labels and shared pair tests."""
from time import perf_counter, process_time

import numpy as np

from .scoring import hits
from .shared_batches import ap_from_labels, budget_max


def adjacent_opposite_pairs(ordered_ids, ordered_origins, labels):
    """Find the two nearest opposite-label candidates from the other origin per query."""
    pairs = []
    for threshold_labels in labels:
        positive = threshold_labels.astype(bool)
        for label in (False, True):
            left = np.flatnonzero(~ordered_origins & (positive == label))
            right = np.flatnonzero(ordered_origins & (positive != label))
            if len(left) > len(right):
                left, right = right, left
            if not len(left) or not len(right):
                continue
            at = np.searchsorted(right, left)
            before = at > 0
            after = at < len(right)
            pairs.append(np.column_stack((right[at[before]-1], left[before])))
            pairs.append(np.column_stack((left[after], right[at[after]])))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return ordered_ids[np.unique(np.concatenate(pairs), axis=0)]


class InvarianceAudit:
    """Compare strict and label-aware sufficient tests on one prepared arm."""

    def __init__(self, rank, shifts, origins, overlaps, lib, cap=100):
        setup_wall, setup_cpu = perf_counter(), process_time()
        images, slots = rank.shape
        k = min(cap, slots)
        self.rank = rank.ravel().astype(np.int64)
        self.shifts = np.moveaxis(shifts, 0, -1).reshape(rank.size, shifts.shape[0])
        self.origins = origins.ravel()
        ordered = np.argsort(rank, axis=1, kind='stable')
        selected = (ordered[:, :k] + np.arange(images)[:, None] * slots).ravel()
        pooled = np.lexsort((selected, self.rank[selected]))
        pooled_ids = selected[pooled]
        self.globals = np.column_stack((pooled_ids[:-1], pooled_ids[1:]))
        # Within-source ordering survives every admitted edit by construction.
        self.globals = self.globals[self.origins[self.globals[:, 0]] != self.origins[self.globals[:, 1]]]

        boundaries = []
        for row, (top, remainder, source) in enumerate(zip(ordered[:, :k], ordered[:, k:], origins, strict=True)):
            for origin in (False, True):
                inside = top[source[top] == origin]
                outside = remainder[source[remainder] != origin]
                if len(inside) and len(outside):
                    boundaries.append((row*slots + inside[-1], row*slots + outside[0]))
        self.boundaries = np.asarray(boundaries, dtype=np.int64).reshape(-1, 2)
        self.shared_preparation = timing(setup_wall, setup_cpu)

        wall, cpu = perf_counter(), process_time()
        conflict = []
        labels = []
        for row, (top, ov, source) in enumerate(zip(ordered[:, :k], overlaps, origins, strict=True)):
            selected_ov = ov[top]
            labels.append(hits(selected_ov, lib))
            eligible = (selected_ov >= .5).astype(np.int32)
            has_edge = (eligible @ eligible.T > 0) & (source[top][:, None] != source[top])
            left, right = np.nonzero(np.triu(has_edge, 1))
            conflict.append(np.column_stack((top[left], top[right])) + row*slots)
        self.competitors = np.concatenate(conflict)
        labels = np.concatenate(labels, axis=1)[:, pooled]
        self.semantic = adjacent_opposite_pairs(pooled_ids, self.origins[pooled_ids], labels)
        self.anchor_ap = ap_from_labels(labels, sum(o.shape[1] for o in overlaps))
        self.label_preparation = timing(wall, cpu)

    def unresolved(self, pairs, budget):
        left, right = pairs.T
        gap = self.rank[left] - self.rank[right]
        delta = self.shifts[left] - self.shifts[right]
        upper = gap + budget_max(delta, budget)
        return int(np.count_nonzero((upper > 0) | ((upper == 0) & (left > right))))

    def check(self, budget, label_aware):
        uncertain = self.unresolved(self.boundaries, budget)
        if uncertain:
            return False, 'membership', uncertain
        if not label_aware:
            uncertain = self.unresolved(self.globals, budget)
            return not uncertain, 'strict_pooled' if uncertain else 'certified', uncertain
        uncertain = self.unresolved(self.competitors, budget)
        if uncertain:
            return False, 'local_competitors', uncertain
        uncertain = self.unresolved(self.semantic, budget)
        return not uncertain, 'opposite_labels' if uncertain else 'certified', uncertain


def timing(wall, cpu):
    return dict(wall_seconds=perf_counter()-wall, cpu_seconds=process_time()-cpu)
