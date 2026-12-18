from itertools import chain, combinations
import unittest

import numpy as np

from certify import exact_members, stages
from replay import ObservedReplay
from recodit.certification import Order
from recodit.shared_batches import budget_max


class RankAndQuotaTests(unittest.TestCase):
    def test_optional_predecessors_fill_a_fixed_image_quota(self):
        rank=np.array([[3,4],[0,1]])
        shifts=np.array([[[2,2],[2,0]]])
        origin=np.array([[False,False],[False,True]])
        overlaps=[np.array([[.8],[.0]]),np.empty((2,0))]
        old=stages((rank,shifts,origin),overlaps,(0,),1,mode="A6-LocalTopK",cap=1)[0]
        new=stages((rank,shifts,origin),overlaps,(0,),1,mode="A6-Quota",cap=1)[0]
        profile=ObservedReplay(rank,shifts,origin,overlaps,None,cap=1)
        self.assertEqual(new,(profile.evaluate_j10(()),profile.evaluate_j10((0,))))
        self.assertLess(new[1],old[1])

    def test_shared_membership_and_quota_on_complete_small_catalogues(self):
        rng=np.random.default_rng(10101)
        choices=list(chain.from_iterable(combinations(range(4),s) for s in range(3)))
        for i in range(48):
            source=rng.integers(0,2,size=(3,7),dtype=bool)
            rank=rng.integers(0,10,size=source.shape)
            rank_order=np.argsort(rank.ravel(),kind="stable")
            shifts=np.empty((4,*rank.shape),dtype=np.int32)
            shifts.reshape(4,-1)[:,rank_order]=np.sort(rng.integers(0,20,size=(4,rank.size)),axis=1)
            overlaps=[rng.choice([.4,.5,.5,.65,.95],size=(7,3)) for _ in range(3)]
            p=ObservedReplay(rank,shifts,source,overlaps,None,cap=3)
            possible=np.zeros(rank.shape,dtype=bool)
            necessary=np.ones(rank.shape,dtype=bool)
            scores=[]
            for c in choices:
                keys=rank+shifts[list(c)].sum(axis=0)
                selected=np.argsort(keys,axis=1,kind="stable")[:,:3]
                used=np.zeros(rank.shape,dtype=bool)
                np.put_along_axis(used,selected,True,axis=1)
                possible |= used
                necessary &= used
                scores.append(p.evaluate_j10(c))
            move=np.moveaxis(shifts,0,-1)
            ceiling=rank+budget_max(move,2)
            for r,h,o,sh,c,p in zip(rank,ceiling,source,move,necessary,possible,strict=True):
                order=Order.build(r,r,h,o)
                lo,hi=exact_members(order,r,sh,2,3)
                np.testing.assert_array_equal(lo,c)
                np.testing.assert_array_equal(hi,p)
            base=stages((rank,shifts,source),overlaps,tuple(range(4)),2,cap=3)[0]
            new=stages((rank,shifts,source),overlaps,tuple(range(4)),2,mode="A6-Quota",cap=3)[0]
            self.assertTrue(base[0]<=new[0]<=min(scores)<=max(scores)<=new[1]<=base[1])


if __name__=="__main__":
    unittest.main()

