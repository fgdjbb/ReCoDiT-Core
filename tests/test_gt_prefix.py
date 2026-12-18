"""Independent COCO tests on declared finite reference catalogs."""
from itertools import product
from math import lcm
import unittest

import numpy as np

from recodit.gt_prefix import certificate_paths
from recodit.official_coco import evaluate, ordered
from recodit.operators import iou, xyxy
from scripts.j_exact_reference import check_known_answer


def finite_ranks(score, extras, grid):
    ref = np.r_[score.ravel(), extras]
    ranks = np.empty(ref.size, dtype=np.int64)
    ranks[ordered(ref)] = np.arange(ref.size)
    return (ranks[:score.size] * (grid // (ref.size-1))).reshape(score.shape)


class ReferenceCertificateTests(unittest.TestCase):
    def test_disjoint_witness_and_distinct_gt_count(self):
        check_known_answer()

    def test_joint_domain_differs_from_cartesian_domain(self):
        boxes = np.array([[[.25,.25,.2,.2],[.75,.75,.2,.2]]])
        gt = [np.array([[.15,.15,.35,.35]])]
        bg = np.array([[0.,1.]])
        donor = np.array([[1.,0.]])
        mask = np.array([[True,False]])
        response = []
        for add in (False,True):
            rank0 = finite_ranks(bg,[-1.] if add else [],2)
            rank1 = finite_ranks(donor,[2.] if add else [],2)
            hybrid = np.where(mask,rank1,rank0)
            response.append(evaluate(boxes,-hybrid,gt,cap=2)[0]-evaluate(boxes,-rank0,gt,cap=2)[0])
        np.testing.assert_allclose(response,[50,0],atol=1e-10)
        paired = [b-a for a,b in zip(response,response,strict=True)]
        product_domain = [b-a for a,b in product(response,response)]
        np.testing.assert_allclose([min(paired),max(paired)],[0,0],atol=1e-10)
        np.testing.assert_allclose([min(product_domain),max(product_domain)],[-50,50],atol=1e-10)

    def test_gt_certificates_contain_named_insert_delete_joint_edits(self):
        rng = np.random.default_rng(1919)
        gt = [np.array([[.15,.15,.35,.35],[.45,.45,.65,.65]])]*2
        prototypes = np.array([[.25,.25,.2,.2],[.55,.55,.2,.2],[.8,.8,.15,.15],
                               [.28,.25,.21,.22],[.42,.43,.43,.55]])
        edits = list(product((None,0,1),(None,2,3)))
        n = 2*5
        grid = lcm(n,n+1,n+2)
        checked, gains = 0, 0
        for _ in range(24):
            slots = rng.integers(len(prototypes),size=(2,5))
            boxes = prototypes[slots]
            ov = [iou(xyxy(box),g) for box,g in zip(boxes,gt,strict=True)]
            ref_bank = rng.integers(-3,4,size=(2,4))
            scores = rng.integers(-3,4,size=(2,2,5))
            mask = rng.integers(0,2,size=(2,5)).astype(bool)
            ranks = []
            for delete, insert in edits:
                candidates = [i for i in (0,1) if i!=delete]
                if insert is not None:
                    candidates.append(insert)
                a,b = [finite_ranks(s,ref[candidates],grid)
                       for s,ref in zip(scores,ref_bank,strict=True)]
                ranks.append(np.where(mask,b,a))
            shapes = np.stack(ranks)
            paths,_ = certificate_paths(shapes[0],shapes.min(0),shapes.max(0),mask,ov,k=3)
            a3,a5 = paths['A3'],paths['A5']
            self.assertLessEqual(a3[0]-1e-10,a5[0])
            self.assertLessEqual(a5[1],a3[1]+1e-10)
            gains += (a5[1]-a5[0]) < (a3[1]-a3[0])-1e-10
            for rank in ranks:
                v = evaluate(boxes,-rank,gt,cap=3)[0]
                self.assertLessEqual(a5[0]-1e-10,v)
                self.assertLessEqual(v,a5[1]+1e-10)
                checked += 1
        self.assertEqual(checked,216)
        self.assertGreater(gains,0)


if __name__ == "__main__":
    unittest.main()
