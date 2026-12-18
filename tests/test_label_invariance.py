import unittest

import numpy as np

from recodit.label_invariance import InvarianceAudit
from recodit.shared_batches import ProfileReplay


class LabelInvarianceTests(unittest.TestCase):
    def test_equal_labels_can_exchange_positions(self):
        rank = np.array([[0], [1]])
        shifts = np.array([[[2], [0]]])
        origins = np.array([[False], [True]])
        overlaps = [np.array([[1.]]), np.array([[1.]])]
        proof = InvarianceAudit(rank, shifts, origins, overlaps, None, 1)
        self.assertEqual(proof.check(1, False), (False, 'strict_pooled', 1))
        self.assertEqual(proof.check(1, True), (True, 'certified', 0))
        self.assertEqual(ProfileReplay(overlaps, None, 1).evaluate(rank+shifts[0]), proof.anchor_ap)

    def test_opposite_labels_and_competitors_are_distinct(self):
        rank = np.array([[0], [1]])
        shifts = np.array([[[2], [0]]])
        origins = np.array([[False], [True]])
        proof = InvarianceAudit(rank, shifts, origins, [np.array([[1.]]), np.zeros((1, 0))], None, 1)
        self.assertEqual(proof.check(1, True), (False, 'opposite_labels', 1))
        proof = InvarianceAudit(rank.T, shifts.transpose(0, 2, 1), origins.T, [np.ones((2, 1))], None, 2)
        self.assertEqual(proof.check(1, True), (False, 'local_competitors', 1))
