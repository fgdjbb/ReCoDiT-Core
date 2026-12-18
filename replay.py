"""Exact ranking and matching for each requested reference subset."""
from itertools import chain, combinations
from math import comb
from time import perf_counter

import numpy as np

from recodit.compact_replay import CompactReplay
from recodit.exact_ap import ap_points, coco_grid, events
from recodit.scoring import hits


class ObservedReplay(CompactReplay):
    def __init__(self, base, shifts, source, overlaps, lib, cap=100):
        super().__init__(base, shifts, source, overlaps, lib, cap)
        reconstructed_ids = []
        for ranks, sources in zip(base, source, strict=True):
            kept = []
            for origin in (False, True):
                ids = np.flatnonzero(sources == origin)
                kept.extend(ids[np.argsort(ranks[ids], kind="stable")[:cap]])
            kept = np.sort(kept)
            pad = np.setdiff1d(np.arange(base.shape[1]), kept, assume_unique=True)
            reconstructed_ids.append(np.sort(np.r_[kept, pad[:self.width - len(kept)]]))
        self.identities = np.stack(reconstructed_ids)
        self.full_width = base.shape[1]

    def labels(self, selected, with_identity=False):
        scorer = self.scorer
        shift = self.shifts[list(selected)].sum(axis=0) if selected else 0
        keys = self.base + shift
        choice = np.argsort(keys, axis=1, kind="stable")[:, :scorer.cap]
        pooled = np.argsort(np.take_along_axis(keys, choice, axis=1).ravel(), kind="stable")
        columns = np.zeros((len(choice), 10, choice.shape[1]), dtype=np.int8)
        for i, (row, candidate, allowed, cache) in enumerate(
                zip(scorer.overlaps, choice, scorer.eligible, scorer.cache, strict=True)):
            mask = allowed[candidate]
            if mask.any():
                selected = candidate[mask]
                key = selected.tobytes()
                if key not in cache:
                    cache[key] = hits(row[selected], scorer.library)
                columns[i][:, mask] = cache[key]
        labels = columns.transpose(1, 0, 2).reshape(10, -1)[:, pooled]
        if with_identity:
            ids = np.take_along_axis(self.identities, choice, axis=1)
            return labels, (ids + self.full_width * np.arange(len(ids))[:, None]).ravel()[pooled]
        return labels

    def evaluate_j10(self, selected, contract="R"):
        labels = self.labels(selected)
        g = self.scorer.gt_count
        def level(label):
            return (*events(label.cumsum(dtype=np.int64), g), g)
        levels = [level(label) for label in labels]
        if contract == "C":
            return float(100 * np.stack([coco_grid(*row) for row in levels]).mean())
        return ap_points(levels)


def subsets(j, b, sampled=False):
    if not sampled:
        return chain.from_iterable(combinations(range(j), k) for k in range(b + 1))
    rng = np.random.default_rng(101012 + j * 100 + b)
    choices = [(), tuple(range(b)), tuple(range(j - b, j))]
    choices.extend(tuple(sorted(rng.choice(j, k, replace=False).tolist()))
                   for k in range(1,b + 1) for _ in range(8))
    return iter(dict.fromkeys(choices))


def enumeration(profiles, choices, seconds):
    rows = []
    start = perf_counter()
    for choice in choices:
        if perf_counter() - start >= seconds:
            break
        a, b = [p.evaluate_j10(choice) for p in profiles]
        rows.append((choice, a, b))
    return rows

