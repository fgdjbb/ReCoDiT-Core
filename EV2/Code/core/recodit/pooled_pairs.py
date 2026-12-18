"""Pooled rank positions from exact shared-budget cross-origin tests."""
from dataclasses import dataclass

import numpy as np

from .shared_batches import budget_max


@dataclass
class RelevantPooledOrder:
    marginal: object
    rank: np.ndarray
    shifts: np.ndarray
    budget: int
    relevant: np.ndarray

    def _prefix_size(self, queries, opponents, guaranteed):
        """Count always-before or potentially-before opponents in source order."""
        answer = np.empty(len(queries), dtype=np.int64)
        block = 8192
        for offset in range(0, len(queries), block):
            ids = queries[offset:offset + block]
            low = np.zeros(len(ids), dtype=np.int64)
            high = np.full(len(ids), len(opponents), dtype=np.int64)
            while np.any(low < high):
                active = np.flatnonzero(low < high)
                mid = (low[active] + high[active]) // 2
                a, b = opponents[mid], ids[active]
                if not guaranteed:
                    a, b = b, a
                max_gap = self.rank[a] - self.rank[b] + budget_max(
                    self.shifts[a] - self.shifts[b], self.budget)
                before = (max_gap < 0) | ((max_gap == 0) & (a < b))
                if not guaranteed:
                    before = ~before
                low[active[before]] = mid[before] + 1
                high[active[~before]] = mid[~before]
            answer[offset:offset + len(ids)] = low
        return answer

    def positions(self, certain, possible):
        early, late = self.marginal.positions(certain, possible)
        for origin in (False, True):
            own = self.marginal.origin == origin
            own_ids = np.flatnonzero(own)
            own_order = own_ids[np.argsort(self.marginal.original[own_ids])]
            if (np.diff(self.shifts[own_order], axis=0) < 0).any():
                raise ValueError('each reference contribution must respect within-source order')
            queries = np.flatnonzero(own & self.relevant & possible)
            if not len(queries):
                continue
            for members, out, guaranteed in ((certain, early, True), (possible, late, False)):
                other_ids = np.flatnonzero(~own & members)
                opponents = other_ids[np.argsort(self.marginal.original[other_ids])]
                own_keys = self.marginal.original[own_order[members[own_order]]]
                own_before = np.searchsorted(own_keys, self.marginal.original[queries])
                refined = 1 + own_before + self._prefix_size(queries, opponents, guaranteed)
                out[queries] = (np.maximum if guaranteed else np.minimum)(out[queries], refined)
        return early, late
