"""Pinned end-to-end over all 160 arms with reusable setup. Keep software recall gates separate."""
from sparse import *
from decide import *
from functools import lru_cache
from time import perf_counter as clock
@lru_cache(maxsize=16384)
def gates(buf,g):
 seq=np.frombuffer(buf,'i4')
 j=np.arange(1,len(seq)+1);rc=j/float(g);pr=j/(seq.astype(float)+np.spacing(1))
 ix=np.searchsorted(rc,np.linspace(.0,1.,101),side='left')
 return float(np.sum(np.r_[np.maximum.accumulate(pr[::-1])[::-1],0][ix]))
def fvalue(pp,g):return sum(gates(np.asarray(p,'i4').tobytes(),g) for p in pp)*(10/101)
