"""Existing Round 12.2 fixtures only. Extracted definitions from stress.py and ablation/synthetic.py."""
import numpy as np
def twin():
    r=np.array([[0,1],[4,5]])
    h=np.array([[[2,0],[2,2]],[[0,0],[2,0]]])
    return (r,h,np.array([[False,True]]*2)),[np.array([[1.,.97],[1.,0.]])]*2,2,1
def case(r,h,o,v,k,b=1):
 return (np.array([r]),np.array(h)[:,None],np.array([o],bool)),[np.array(v,float)],k,b
def targeted():
 x=case([0,1,2],[[2,2,0]],[0,0,1],[[1,.97],[1,0],[0,0]],2)
 yield '1-Greedy',x,{}
 yield '2-Multiple',case([0,1,3],[[2,0,2]],[0,1,0],[[1,.98,.97],[1,0,0],[0,1,0]],3),{}
 yield '3-OneLeaf',twin(),{'nodes':3}
 yield '4-Truncation',case([0,1,2],[[2,2,0]],[0,0,1],[[1,0],[.96,1],[0,0]],2),{}
 yield '5-Pooled',case([0,2,1],[[3,0,3]],[0,1,0],[[1],[0],[.8]],3),{}
 yield '6-Joint',twin(),{}
 yield '7-Tie',case([0,0],[[1,1]],[0,1],[[1,1],[0,1]],2),{}
 yield '7-ReverseTie',case([1,0],[[0,1]],[0,1],[[1,1],[0,1]],2),{}
 for key,limit in [('paths',1),('nodes',0),('global_nodes',6),('seconds',0),('products',2),('group',3)]:
  yield '8-'+key,twin(),{key:limit}
 yield '8-Vertices',case(list(range(129)),[[0]*129],[0]*129,[[1]]*129,129),{}
