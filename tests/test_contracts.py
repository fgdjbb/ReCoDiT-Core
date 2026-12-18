from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from ap_contracts import grid_disagreements
from numerical_audit import official
from recodit.exact_ap import (
    ap_points, coco_grid, difference, events, margin_status, outward_c,
    rational_grid, require_ordinary,
)
from recodit.certification import IOU


class ContractTests(unittest.TestCase):
    def test_exact_100_gt_boundary(self):
        count = np.arange(1,36)
        r = ap_points([(count,count,100)] * 10)
        c = ap_points([(count,count,100)] * 10,"C")
        self.assertEqual(r, Fraction(3600,101))
        self.assertAlmostEqual(float(r-c), 100/101, places=13)
        np.testing.assert_array_equal(coco_grid(count,count,100),official([1]*35,100)[0,:,0])

    def test_grid_and_precision_ties(self):
        self.assertIn((35,35,36),grid_disagreements(100))
        self.assertEqual(grid_disagreements(1516),[])
        for g in (1,100,101,1516):
            for labels in ([0,1,0,1] if g>1 else [0,1,0], [0,0,0], [1,0,0]):
                positions,count=events(np.cumsum(labels),g)
                observed=official(labels,g,empty_cat=True)
                np.testing.assert_array_equal(coco_grid(positions,count,g),observed[0,:,0])
                self.assertTrue(np.all(observed[:,:,1]==-1))
                float_points=Fraction.from_float(float(100*observed[:,:,0].mean()))
                endpoints=outward_c(*(ap_points([(positions,count,g)] * 10,"C"),)*2)
                self.assertLessEqual(endpoints[0],float_points)
                self.assertLessEqual(float_points,endpoints[1])

    def test_no_gt_ignore_crowd_and_margins(self):
        for kwargs in (dict(positive_gt=0),dict(positive_gt=1,ignore=True),dict(positive_gt=1,crowd=True)):
            with self.assertRaises(ValueError):
                require_ordinary(**kwargs)
        for value in ("0.50", "0.75", "1.00"):
            edge = Fraction(value)
            close=Fraction(1,10**15)
            self.assertEqual(margin_status((-edge,-edge),value),-1)
            self.assertEqual(margin_status((-edge,-edge+close),value),0)
            self.assertEqual(margin_status((edge,edge),value),1)
            self.assertEqual(margin_status(difference((edge,edge),(edge,edge)),0),0)
            self.assertEqual(margin_status(difference((edge,edge),(edge-close,edge+close)),0),0)

    def test_iou_ties_topk_competition(self):
        result=official([0,1,1],2,cap=2,ties=True,iou=.5)
        np.testing.assert_array_equal(result[0,:,0],coco_grid(*events(np.array([0,1]),2),2))
        np.testing.assert_array_equal(result[1,:,0],0.)

    def test_exhaustive_bounds_against_independent_rational_formula(self):
        for labels in product((0,1),repeat=6):
            truth=np.asarray(labels).cumsum()
            pos=np.arange(1,len(labels)+1)
            for gt in (max(1, sum(labels)),101):
                low=np.maximum(0,truth-1)
                high=np.minimum.reduce([truth+1,pos,np.full(6,gt)])
                observed=rational_grid(*events(truth,gt),gt)
                independent=[max((Fraction(int(t),int(k)) for k,t in zip(pos,truth,strict=True)
                                  if 100*int(t)>=gt*r),default=Fraction(0)) for r in range(101)]
                self.assertEqual(independent,observed)
                for fn in (rational_grid,coco_grid):
                    a,b,c=[fn(*events(v,gt),gt) for v in (low,truth,high)]
                    self.assertTrue(all(x<=y<=z for x,y,z in zip(a,b,c,strict=True)))


if __name__=="__main__":
    unittest.main()

