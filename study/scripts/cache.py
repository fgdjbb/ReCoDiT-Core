"""Direct paired replay with geometry memoization, no certificate or historical scorer."""
from point import *
from functools import lru_cache
import resource,sys
def rmapping(d,arm,n=16):
 x,y=d['sc'];a,b=d['ref'];m,q=x.shape
 r=ranks(x);dst,src=index_pair(d['pairs'],q,arm)
 other=ranks(y).ravel()[src]
 r.flat[dst]=other;mask=np.zeros(r.shape,bool);mask.flat[dst]=1
 return r,mask,dst,src
def increments(vals,pool,n):
 # Descending, strict. For ties, reference follows anchors.
 return np.array([np.searchsorted(np.sort(-y),-vals,side='left') for y in pool.reshape(n,-1)],dtype='i4')
def summands(pp,G):
 n=0;den=1;grid=100
 for j in range(len(pp),0,-1):
  k=int(pp[j-1])
  if j*den>n*k:n,den=j,k
  grid=min(grid,100*j//G)
  below=100*(j-1)//G if j>1 else -1
  if grid>below:
   yield F(n*(grid-below),den)
   grid=below
@lru_cache(maxsize=16384)
def perlevel(buf,G):
 return sum(summands(np.frombuffer(buf,dtype=np.int32),G),F(0))
class Simple:
 def __init__(self,d,k,arm,n=16):
  self.G=d['stat']['gt'];self.k=k
  ov=d['ovs'][0];r,mask,dst,src=rmapping(d,arm,n)
  self.m,self.q=m,q=r.shape
  self.big=m*q
  # Rows from A after deleting the overwritten positions. An A tail below K cannot enter.
  a=np.where(mask,r.size+1,r)
  ka=np.argsort(a,axis=1,kind='stable')[:,:k]
  assert np.all(~mask[np.arange(m)[:,None],ka])
  self.mix=np.unique(dst//q);self.donor=dst
  self.k0=(ka+np.arange(m)[:,None]*q).astype('i4')
  self.available=self.k0[self.mix]
  self.ii=np.r_[self.available.ravel(),dst]
  self.byrow=np.unique(self.ii//q,return_inverse=True)[1]
  self.aa=np.where(mask,0,r)
  self.allA=u=self.k0.ravel()[np.argsort(r.ravel()[self.k0.ravel()])]
  self.ua=u.astype('i8');self.br=r.ravel()[u]; self.index=np.full(r.size,-1,'i4')
  self.index[u]=np.arange(len(u),dtype=np.int32)
  self.ha=increments(d['sc'][0].ravel()[u],d['ref'][0],n)
  self.rb=r.ravel()[dst];self.hb=increments(d['sc'][1].ravel()[src],d['ref'][1],n)
  self.idxA=self.index[self.available.ravel()]
  self.mxslots=np.full((len(self.mix),q),r.size*4,dtype='i4')
  self.jidx=self.byrow,self.ii%q
  self.good=np.zeros(r.size,bool);self.memo={};self.ov=ov
  for i,v in enumerate(ov):
   if v.shape[1]:self.good[i*q:i*q+q]=np.max(v,axis=1)>=.5
  self.labs=np.zeros((m*q,10),'i1')
  for i,row in enumerate(self.k0):self.update(i,row)
  self.anyA=np.flatnonzero(self.good[u])
  self.pos=np.zeros(r.size,'i4')
  self.sel=self.k0.copy()
 def update(self,i,row):
  cells=row[self.good[row]]
  if not len(cells):return
  key=tuple(cells)
  hit=self.memo.get(key)
  if hit is None:
   w=self.ov[i][cells%self.q]
   hit=np.zeros((len(cells),10),'i1')
   for j,h in enumerate(TH):
    free=np.ones(w.shape[1],bool)
    for z,line in enumerate(w):
     choices=np.where(free,line,0.)[::-1]
     ix=len(free)-1-choices.argmax()
     if free[ix] and line[ix]>=h:hit[z,j]=1;free[ix]=False
   self.memo[key]=hit
  self.labs[cells]=hit
 def run(self,S,details=False):
  ra=self.br.copy();rb=self.rb.copy()
  for b in S:ra+=self.ha[b];rb+=self.hb[b]
  q,k=self.q,self.k
  # Redo all affected image caps. Ties in each row by physical query.
  self.mxslots[self.jidx]=np.r_[ra[self.idxA],rb]
  take=np.argsort(self.mxslots,axis=1,kind='stable')[:,:k]+self.mix[:,None]*q
  for j in np.flatnonzero(np.any(take!=self.sel[self.mix],axis=1)):
   self.update(self.mix[j],take[j])
  self.sel[self.mix]=take
  # Number removed from each A-only top-K equals number of admitted B positions.
  yes=self.index[take]<0
  removal=np.arange(k)[None,:]>=k-yes.sum(1)[:,None]
  lost=np.sort(self.index[self.available[removal]])
  use=np.isin(self.donor,take[yes],assume_unique=True)
  new=self.donor[use]
  code=rb[use].astype('i8')*self.big+new
  idx=np.argsort(code)
  # Positions among all A top-K, including FPs and rows with no geometric edge.
  at=np.searchsorted(ra*self.big64+self.ua,code[idx])
  assert len(at)==len(lost)
  ind=self.anyA;rel=ind[~np.isin(ind,lost,assume_unique=True)]
  ar=self.allA[rel];br=new[idx]
  self.pos[ar]=1+rel-np.searchsorted(lost,rel)+np.searchsorted(at,rel,side='right')
  self.pos[br]=1+at-np.searchsorted(lost,at)+np.arange(len(at))
  good=np.r_[ar,br];p=self.pos[good];labs=self.labs[good].T
  pp=[np.sort(p[w>0]) for w in labs]
  a=sum(perlevel(z.tobytes(),self.G) for z in pp)*F(10,101)
  if details:return a,pp
  return a
 @property
 def big64(self):return np.int64(self.big)
