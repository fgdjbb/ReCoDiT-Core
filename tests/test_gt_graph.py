from itertools import combinations, product
import unittest
import numpy as np

from recodit.gt_graph import matching_events,cover_events
from recodit.gt_prefix import gt_witness_events

def exact_occupancy(edges,order,k):
    return min(len(t) for r in range(edges.shape[1]+1)
               for t in combinations(range(edges.shape[1]),r)
               if all(edges[x,list(t)].any() for x in order[:k]))

class GraphPrefixTest(unittest.TestCase):
    def test_separating_examples(self):
        g=np.array([[1,0,0],[1,0,0],[0,1,1]],dtype=bool)
        take=np.ones(3,dtype=bool)
        ix=np.arange(1,4)
        self.assertEqual(len(gt_witness_events(g,take,take,ix,ix)[0]),3)
        self.assertEqual(len(matching_events(g,take,ix)),2)
        g=np.array([[1,1,0],[0,1,1],[1,0,1]],dtype=bool)
        self.assertEqual(len(gt_witness_events(g,take,take,ix,ix)[1]),1)
        self.assertEqual(len(cover_events(g,take,ix)),2)

    def test_incremental_cardinalities_equal_direct_brute_force(self):
        rng=np.random.default_rng(541)
        for _ in range(60):
            edge=rng.random((5,4))<.45
            timing=rng.permutation(5)+1
            active=edge.any(1)
            order=np.flatnonzero(active)
            order=order[np.argsort(timing[order])]
            upper=matching_events(edge,active,timing)
            lower=cover_events(edge,active,timing)
            for prefix in range(1,6):
                entered=order[timing[order]<=prefix]
                gra=[[-1,*np.flatnonzero(edge[a])] for a in entered]
                largest=max(sum(g>=0 for g in x) for x in product(*gra)
                            if len({g for g in x if g>=0})==sum(g>=0 for g in x))
                self.assertEqual(sum(t<=prefix for t in upper),largest)
                self.assertEqual(sum(t<=prefix for t in lower),exact_occupancy(edge,entered,len(entered)))
