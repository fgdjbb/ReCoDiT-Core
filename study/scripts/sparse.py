"""Exact replay by counting insertions. Uses two ordered sources. No graph or search over local paths."""
from tailbound import bothcuts,hits
from cache import *
class Sparse:
 def __init__(self,d,k,arm,n,b):
  r,mask,dst,src=rmapping(d,arm,n);m,q=r.shape
  if np.any(mask.sum(1)>min(k,q-k)) or len(set(src))!=len(src):raise ValueError('fallback to ordinary replay')
  top=np.argsort(np.where(mask,r.size+1,r),axis=1,kind='stable')[:,:k]+np.arange(m)[:,None]*q
  self.A=A=top.ravel()[np.argsort(r.ravel()[top.ravel()])]
  idx=np.empty(r.size,'i8');idx[A]=np.arange(len(A));at=idx[top]
  order=np.argsort(r.ravel()[dst]);self.B=B=dst[order];src=src[order]
  by=defaultdict(list);self.T=T=np.empty(len(B),'i8')
  for j,im in enumerate(B//q):
   T[j]=at[im,-1-len(by[im])];by[im].append(j)
  self.a,self.c=r.ravel()[A],r.ravel()[B]
  self.da,self.db=[increments(v,p,n) for v,p in zip([d['sc'][0].ravel()[A],d['sc'][1].ravel()[src]],d['ref'])]
  self.L,self.H=bothcuts(A,B,self.a,self.c,self.da,self.db,b)
  self.b=b;self.q=q;self.G=d['stat']['gt'];self.ov=d['ovs'][0]
  # Only candidates with an edge at the lowest IoU can consume a GT.
  rows={}
  for i,w in enumerate(self.ov):
   if w.shape[1]:
    a=at[i][np.max(w[top[i]%q],axis=1)>=.5]
    if len(a) or i in by:rows[i]=a
  self.eligible=U=np.sort(np.concatenate(list(rows.values()) or [np.empty(0,"i8")])).astype('i8')
  self.lab=np.zeros((10,len(U)+len(B)),'i1')
  p=self.cuts(());self.variable={};self.cache={}
  for i,a in rows.items():
   j=np.asarray(by[i],'i8')
   subset=np.r_[np.searchsorted(U,a),len(U)+j]
   data=i,a,j,subset
   uncertain=np.any((self.L[j]<=T[j])&(T[j]<self.H[j]))
   if len(j) and (uncertain or np.any((self.L[j,None]<=a)&(a<self.H[j,None]))):self.variable[i]=data
   self.update(p,data)
  self.coords=np.zeros(self.lab.shape[1],'i4')
 def cuts(self,S):
  assert len(S)<=self.b and len(S)==len(set(S))
  lo=self.L.copy();hi=self.H.copy()
  # Balanced search for the first A candidate following each B score.
  br=self.c.copy()
  for t in S:br+=self.db[t]
  while np.any(lo<hi):
   j=np.flatnonzero(lo<hi);mid=(lo[j]+hi[j])//2
   ar=self.a[mid].copy()
   for t in S:ar+=self.da[t,mid]
   before=(ar<br[j])|((ar==br[j])&(self.A[mid]<self.B[j]))
   lo[j[before]]=mid[before]+1;hi[j[~before]]=mid[~before]
  return lo
 def update(self,p,data):
  i,a,j,ix=data
  live=j[p[j]<=self.T[j]]
  gone=self.T[live]
  take=~np.isin(a,gone,assume_unique=True) if len(gone) else np.ones(len(a),bool)
  xx=np.r_[a[take],p[live]]
  subset=np.r_[ix[:len(a)][take],len(self.eligible)+live]
  order=np.lexsort((subset<len(self.eligible),xx))
  chosen=subset[order]
  key=tuple(chosen)
  if self.cache.get(i)==key:return
  self.cache[i]=key
  slots=np.r_[self.A[a[take]],self.B[live]][order]%self.q
  self.lab[:,ix]=0;self.lab[:,chosen]=hits(self.ov[i],slots)
 def run(self,S,details=False):
  p=self.cuts(S)
  assert np.all(p[:-1]<=p[1:])
  for data in self.variable.values():self.update(p,data)
  use=np.flatnonzero(p<=self.T);ins=p[use];lost=np.sort(self.T[use]);u=self.eligible
  self.coords[:len(u)]=1+u+np.searchsorted(ins,u,'right')-np.searchsorted(lost,u)
  self.coords[len(u)+use]=1+ins+np.arange(len(ins))-np.searchsorted(lost,ins)
  seq=[np.sort(self.coords[row>0]) for row in self.lab]
  val=sum(perlevel(r.tobytes(),self.G) for r in seq)*F(10,101)
  return (val,seq) if details else val
