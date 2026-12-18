"""Brute-force pair and COCO tests on fixed synthetic batch catalogues."""
from itertools import combinations
import unittest

import numpy as np

from recodit.certification import Order
from recodit.official_coco import evaluate as coco
from recodit.operators import iou, xyxy
from recodit.shared_batches import ProfileReplay, SharedBatchOrder, budget_max, make_ranks


class SharedBatchTests(unittest.TestCase):

    def test_exact_pair_order_reproduces_entire_catalogue_including_ties(self):
        rng = np.random.default_rng(81423)
        n = 6
        ids = np.arange(n)
        for _ in range(64):
            s0 = rng.integers(-2, 3, size=(1, n))
            s1 = rng.integers(-2, 3, size=(1, n))
            r0,h0 = make_ranks(s0, rng.integers(-2, 3, size=(4,2,n)))
            r1,h1 = make_ranks(s1, rng.integers(-2, 3, size=(4,2,n)))
            m = rng.random(n) > .5
            r = np.where(m, r1[0], r0[0])
            h = np.where(m[None,:], h1[:,0,:], h0[:,0,:]).T
            for budget in range(5):
                hi = r+budget_max(h,budget)
                obj=SharedBatchOrder(Order.build(r,r,hi,m),r,h,budget)
                subsets=[sel for k in range(budget+1) for sel in combinations(range(4),k)]
                rows=np.array([r+h[:,list(sel)].sum(axis=1) for sel in subsets])
                keys=rows*n+ids
                expected=(keys[:,:,None]<keys[:,None,:]).all(axis=0)
                np.testing.assert_array_equal(expected,obj.precedes(ids[:,None],ids[None,:]))

    def test_profile_cache_keeps_structural_fps_in_the_ap_sequence(self):
        gt=[np.array([[.15,.15,.35,.35],[.4,.4,.6,.6]])]*2
        candidates=np.array([[.25,.25,.2,.2],[.5,.5,.2,.2],[.8,.8,.1,.1],
                             [.28,.25,.2,.2],[.65,.65,.1,.1]])
        rng=np.random.default_rng(782)
        observed=0
        for _ in range(18):
            boxes=candidates[rng.integers(len(candidates),size=(2,5))]
            ov=[iou(xyxy(x),y) for x,y in zip(boxes,gt,strict=True)]
            run=ProfileReplay(ov,None,cap=3)
            rr=rng.integers(0,6,size=(2,5))
            hh=rng.integers(0,4,size=(4,2,5))
            for j in range(3):
                for ix in combinations(range(4),j):
                    rank=rr+hh[list(ix)].sum(0)
                    points=run.evaluate(rank)
                    self.assertAlmostEqual(points,coco(boxes,-rank,gt,cap=3)[0],places=10)
                    observed+=1
        self.assertEqual(observed,198)


if __name__ == '__main__':
    unittest.main()
