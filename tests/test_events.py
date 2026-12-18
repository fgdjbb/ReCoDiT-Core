import unittest
from fractions import Fraction
import numpy as np
from ledger import recalc, nested, digest
from recodit.exact_ap import validate_events, events, rational_grid, coco_grid, ap_points
from recodit.review_verify import grid

def side(a):
    return dict(events=[a]*10,ap=str(sum(grid(a,3,'R'))*Fraction(100,101)))

class CanonicalTests(unittest.TestCase):
    def test_invalid(self):
        for p,t in [([2],[1]),([1,2],[1,1]),([1,2],[0,0]),([1,1],[0,1]),
                    ([1,3,2],[0,1,2]),([1,2],[1,0]),([1],[2]),([1,4],[0,4]),
                    ([1],[-1]),([1.],[1]),([True],[0]),([1],[True]),([1,2],[0])]:
            for fun in (validate_events, rational_grid, coco_grid):
                with self.subTest(p=p,t=t,fn=fun.__name__), self.assertRaises(ValueError):
                    fun(np.array(p),np.array(t),3)
    def test_lengths(self):
        e=np.array([],dtype=int)
        validate_events(e,e,3,n=0)
        self.assertEqual(ap_points([(e,e,3)]*10),0)
        for n,p,t in [(1,e,e),(0,[1],[0]),(2,[1,3],[0,2]),(-1,e,e),(True,e,e),(1.5,e,e)]:
            with self.assertRaises(ValueError):
                validate_events(np.asarray(p),np.asarray(t),3,n=n)
    def test_legal(self):
        for a in [[0,0,0],[1,1,1],[0,0,3],[0,1,2,3],[1,1,3,3]]:
            p,t=events(np.array(a),3)
            validate_events(p,t,3,n=len(a))
            np.testing.assert_array_equal(t[np.searchsorted(p,np.arange(1,len(a)+1),'right')-1],a)
            for c,fn in [('R',rational_grid),('C',coco_grid)]:
                self.assertEqual(list(fn(p,t,3)),grid(np.column_stack((p,t)).tolist(),3,c))
    def test_crossing_and_nesting(self):
        z,u,v=side([[1,0]]),side([[1,1],[3,3]]),side([[1,0],[3,3]])
        with self.assertRaises(ValueError):
            recalc([side([[1,1]]),v],3,3)
        meta=dict(input='i',panel='p',arm='a',catalog='c',support='s',G=3,N=3,
                  contract='R',thresholds='numpy.linspace(.5,.95,10)',version='R11-jumps-v1')
        def check(seq):
            rows=list(zip(('local','separate','component'),[meta]*3,seq))
            nested(rows,meta,{m:digest(p) for m,_,p in rows})
        check(([z,u],[v,u],[v,v]))
        with self.assertRaises(ValueError):
            check(([v,u],[z,u],[v,v]))
