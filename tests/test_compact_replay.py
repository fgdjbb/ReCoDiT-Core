import unittest
from itertools import combinations

import numpy as np

from recodit.compact_replay import CompactReplay
from recodit.shared_batches import ProfileReplay
from scripts.j5_portable_fixture import fixture


class CompactReplayTests(unittest.TestCase):
    def test_compact_is_exact_for_shared_edits_and_ties(self):
        arms, overlaps, *_ = fixture()
        for cap in (1, 10, 100, 120):
            full = ProfileReplay(overlaps, None, cap)
            for arm in arms:
                compact = CompactReplay(*arm, overlaps, None, cap)
                for choice in combinations(range(19), 3):
                    if sum(choice) % 17 != 0:
                        continue
                    base, shift, _ = arm
                    expected = full.evaluate(base + shift[list(choice)].sum(axis=0))
                    self.assertAlmostEqual(compact.evaluate(choice), expected, places=10)
                self.assertLessEqual(compact.width, 2*cap)

    def test_compaction_checks_within_origin_invariance(self):
        rank = np.arange(3)[None]
        shifts = np.array([[[0, 1, 0]]])
        origin = np.full((1, 3), False)
        with self.assertRaisesRegex(ValueError, 'within-origin'):
            CompactReplay(rank, shifts, origin, [np.zeros((3, 1))], None, 1)
