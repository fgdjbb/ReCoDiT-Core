"""Two ordered sources, recipient-only top K, and a displaced tail for each write.
No original certificate or historical outputs used in the computation.
"""
from cache import *
def bothcuts(A,B,a,b,da,db,cap):
 def prefix(sign):
  lo=np.zeros(len(B),'i8');hi=np.full(len(B),len(A),'i8')
  while np.any(lo<hi):
   j=np.flatnonzero(lo<hi);m=(hi[j]+lo[j])//2
   diff=da[:,m]-db[:,j]
   # sign=1 maximizes A-B over S, sign=-1 minimizes it.
   extreme=np.maximum(0,np.sort(sign*diff,axis=0)[-cap:]).sum(axis=0) if cap else 0
   wins=(a[m]-b[j]+(A[m]>B[j])+sign*extreme)<=0
   lo[j[wins]]=m[wins]+1;hi[j[~wins]]=m[~wins]
  return lo
 return prefix(1),prefix(-1)
def hits(w,slots):
 edges=w[slots];out=np.zeros((10,len(slots)),bool)
 if not len(slots):return out
 for j,h in enumerate(TH):
  free=np.ones(w.shape[1],bool)
  for z in np.flatnonzero(np.max(edges,axis=1)>=h):
   row=edges[z];u=len(free)-1-np.where(free,row,0)[::-1].argmax()
   if free[u] and row[u]>=h:out[j,z]=True;free[u]=False
 return out
