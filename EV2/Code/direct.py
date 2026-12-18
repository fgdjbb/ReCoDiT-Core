"""Independent R replay. Sort only mixed images again. Every FP remains in the pooled permutation."""
from data import *
import independent
from fractions import Fraction as F
from recodit.exact_ap import validate_events,ap_points
from time import perf_counter as clock

def canonical(t,g,n):
 c=np.arange(1,len(t)+1,dtype=np.int64)
 if not len(t) or t[0]!=1:t=np.r_[1,t];c=np.r_[0,c]
 validate_events(t,c,g,n)
 return t,c,g

class Replay:
 def __init__(self,a,v,k):
  r,h,o=a;self.a=a;self.k=k
  self.base=independent.Direct(v,k);self.g=self.base.g
  m,q=r.shape;self.m=m;self.q=q;self.n=m*k
  self.mixed=mix=np.flatnonzero(o.any(1))
  self.order=ord=np.argsort(r,axis=1,kind='stable')
  self.route=np.empty_like(ord,dtype='uint16')
  self.route[np.arange(m)[:,None],ord]=np.arange(1,q+1)
  self.sel=ord[:,:k].copy()+np.arange(m)[:,None]*q
  self.rm=r[mix].astype(np.int64);self.hm=h[:,mix,:]
  # Fixed pure-image top K plus all mixed slots, independently of any certificate.
  keep=np.zeros(r.shape,bool);keep.ravel()[self.sel]=True;keep[mix]=True
  self.kept=keep.ravel()
  self.groups=[]
  for z in (False,True):
   ix=np.flatnonzero((o==z)&keep)
   ix=ix[np.argsort(r.ravel()[ix],kind='stable')]
   x=r.ravel()[ix];hh=h.reshape(len(h),-1)[:,ix]
   assert (np.diff(x)>0).all() and all((np.diff(y)>=0).all() for y in hh)
   self.groups.append((ix,x,hh))
  self.loc=np.zeros(r.size,dtype=bool);self.loc[self.sel]=True
  self.lab=np.zeros((10,r.size),np.int32)
  self.edges=np.flatnonzero(self.base.relevant.reshape(r.shape)[mix].any(1))
  for i in np.flatnonzero(self.base.relevant.reshape(r.shape).any(1)):
   self.match(i)
 def match(self,i):
  ids=self.sel[i];rel=ids[self.base.relevant[ids]]
  if len(rel):self.lab[:,rel]=self.base.greedy(rel)
 def run(self,opt):
  mix=self.mixed;sel=self.sel;m,q=self.m,self.q
  if len(mix):
   x=self.rm.copy()
   for b in opt:x+=self.hm[b]
   perm=np.argsort(x,axis=1,kind='stable')
   self.route[mix[:,None],perm]=np.arange(1,q+1)
   self.loc[sel[mix]]=False
   sel[mix]=perm[:,:self.k]+q*mix[:,None];self.loc[sel[mix]]=True
   for j in self.edges:self.match(mix[j])
  groups=[]
  for ix,r,h in self.groups:
   val=r.astype(np.int64,copy=True)
   for b in opt:val+=h[b]
   take=self.loc[ix];ids=ix[take]
   groups.append((ids,val[take]*(m*q)+ids))
  (ia,ka),(ib,kb)=groups
  n=self.n;assert len(ia)+len(ib)==n
  at=np.searchsorted(ka,kb)+np.arange(len(kb))
  fill=np.ones(n,bool);fill[at]=False
  ids=np.empty(n,np.int64);ids[fill]=ia;ids[at]=ib
  positions=np.flatnonzero(self.base.relevant[ids])
  actions=self.lab[:,ids[positions]]
  tp=[positions[row>0]+1 for row in actions]
  ap=sum(independent.interp(x.tobytes(),self.g) for x in tp)*F(10,101)
  return ap,ids,positions,actions,tp

def check_strict(out,g,n,low,high):
 ap,ids,idx,actions,tp=out
 assert len(ids)==n
 levels=[]
 for j,t in enumerate(tp):
  # true prefix is constant on [t_i,t_(i+1)-1]. Check both ends against monotone bounds.
  a,c,_=canonical(t,g,n);levels.append((a,c,g))
  assert (high[j,a-1]>=c).all() and (low[j,np.r_[a[1:]-2,n-1]]<=c).all()
 assert ap==ap_points(levels)
def compare(rep,opt,out):
 ap,ids,idx,actions,tp=out
 val,full,labels,act=rep.base.run(rep.a,opt)
 assert val==ap and np.array_equal(ids,full) and np.array_equal(act[:,idx],actions)
 for row,t in zip(labels,tp):assert np.array_equal(np.flatnonzero(row)+1,t)
def test():
 from fixtures import targeted
 checks=[]
 for label,(a,v,k,b),_ in targeted():
  rep=Replay(a,v,k);cnt=0
  for s in independent.choices(len(a[1]),b):
   out=rep.run(s);compare(rep,s,out);cnt+=1
  checks.append(dict(case=label,count=cnt,passed=True))
 # Existing EV1 real development payload, including its own GT roster, all choices.
 for cat in ('Car','Person','Chair'):
  f=EV1/f'Supports/dev_{cat}_payload.npz'
  with np.load(f) as z:
   ids=z['images'].tolist()
   a=tuple(z['XX_'+k] for k in ['r','h','donor'])
  with np.load(EV1/'FrozenOutputs/dev_0011.npz') as x:
   take=[list(x['images']).index(i) for i in ids]
   boxes=x['pred_boxes'][take].astype(float)*np.tile(x['wh'][take],2)[:,None,:]
  byid=load()[1];v=independent.overlap(boxes,[byid[i,cat][1] for i in ids])
  for k in [20,100]:
   rep=Replay(a,v,k);cnt=0
   for s in independent.choices(len(a[1]),2):
    out=rep.run(s);compare(rep,s,out);cnt+=1
   checks.append(dict(case=f'EV1_dev_{cat}_XX_{k}',count=cnt,passed=True))
   print(checks[-1],flush=True)
 save('Pilot/replay_parity.csv',checks)
if __name__=='__main__':test()
