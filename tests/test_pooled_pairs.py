from itertools import combinations
import unittest

import numpy as np

from recodit.certification import Order
from recodit.pooled_pairs import RelevantPooledOrder
from recodit.shared_batches import budget_max


class PooledPairsTests(unittest.TestCase):
    def test_positions_agree_with_explicit_pair_witnesses(self):
        rng = np.random.default_rng(50162)
        for _ in range(48):
            n, days = rng.integers(5, 30), rng.integers(1, 7)
            origin = rng.random(n) < .5
            base = rng.integers(0, 30, n, dtype=np.int64)
            additions = np.empty((n, days), dtype=np.int64)
            for flag in (False, True):
                ids = np.flatnonzero(origin == flag)
                order = ids[np.argsort(base[ids], kind='stable')]
                additions[order] = np.cumsum(rng.integers(0, 4, (len(ids), days)), axis=0)
            budget = int(rng.integers(days + 1))
            possible = rng.random(n) > .25
            certain = possible & (rng.random(n) > .5)
            relevant = rng.random(n) > .3
            marginal = Order.build(base, base, base + budget_max(additions, budget), origin)
            refined = RelevantPooledOrder(marginal, base, additions, budget, relevant)
            early, late = refined.positions(certain, possible)
            edits = [subset for k in range(budget+1) for subset in combinations(range(days), k)]
            ranks = np.stack([base + additions[:, list(subset)].sum(axis=1) for subset in edits])
            keys = ranks * n + np.arange(n)
            old_early, old_late = marginal.positions(certain, possible)
            improved = relevant & possible
            for j in np.flatnonzero(improved):
                before = keys < keys[:, j, None]
                self.assertEqual(early[j], 1 + np.count_nonzero(before.all(axis=0) & certain))
                self.assertEqual(late[j], 1 + np.count_nonzero(before.any(axis=0) & possible))
            np.testing.assert_array_equal(early[~improved], old_early[~improved])
            np.testing.assert_array_equal(late[~improved], old_late[~improved])
            self.assertTrue(np.all(early >= old_early) and np.all(late <= old_late))


if __name__ == '__main__':
    unittest.main()
