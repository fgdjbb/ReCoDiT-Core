"""Standalone enumeration from bank scores. No imports from certificate or replay."""
import numpy as np
from fractions import Fraction
from itertools import combinations
from functools import lru_cache
from hashlib import sha256
def choices(j,b):
    for size in range(b+1):yield from combinations(range(j),size)
def source(s,batches):
    # ordinal via per-score cumulative bin offsets, stable identity inside each bin
    from recodit.contract import exact64, extent
    a=exact64(s).ravel()
    batches=tuple(map(exact64,batches))
    extent(a.size,a.size+sum(x.size for x in batches))
    if not np.isfinite(a).all():raise ValueError('finite scores required')
    ix=np.lexsort((np.arange(len(a)),-a))
    rank=np.empty(len(a),np.int64);rank[ix]=np.arange(len(a))
    h=[]
    for batch in batches:
        d=-np.asarray(batch,float).ravel()
        # Left insertion into sorted negative values counts strictly higher scores
        h.append(np.searchsorted(np.sort(d),-a,'left').reshape(s.shape))
    return rank.reshape(s.shape),np.array(h)
def exchange(x,y,refs,mapping):
    u,v=[source(bank[...,4],b) for bank,b in zip((x,y),refs,strict=True)]
    result=[]
    for dest in (0,2):
        for donor in (1,3):
            r,h=u[0].copy(),u[1].copy()
            mask=np.zeros_like(r,bool)
            for i,row in enumerate(mapping):
                for a,b in zip(row[dest],row[donor],strict=True):
                    if mask[i,a]:raise ValueError('destination reused')
                    r[i,a],h[:,i,a],mask[i,a]=v[0][i,b],v[1][:,i,b],True
            result.append((r,h,mask))
    return result
def overlap(x,gt):
    from recodit.contract import exact64
    from recodit.operators import iou
    out=[]
    for bank,g in zip(exact64(x),map(exact64,gt),strict=True):
        c=bank[:,:2].astype(float);e=bank[:,2:4].astype(float)*.5
        lo,hi=c-e,c+e
        xy=np.maximum(0,np.minimum(hi[:,None],g[:,2:])-np.maximum(lo[:,None],g[:,:2]))
        intersect=xy[:,:,0]*xy[:,:,1]
        with np.errstate(all='ignore'):
            a=(hi-lo).prod(1)[:,None]
            b=(g[:,2:]-g[:,:2]).prod(1)
            z=intersect/(a+b-intersect)
            danger=(a<np.finfo(float).tiny)|(b<np.finfo(float).tiny)|(~np.isfinite(z))|(z<0)|(z>1)
            danger|=(z>.49)&(z<.96)&(abs(20*z-np.rint(20*z))<1e-11)
        if danger.any():
            z=iou(np.c_[lo,hi],g)
        out.append(z)
    return out
@lru_cache(maxsize=20000)
def interp(buf,g):
    pos=np.frombuffer(buf,dtype=np.int64).tolist()
    j=len(pos);a,b=0,1;total=0
    for k in range(100,-1,-1):
        while j>0 and 100*j>=k*g:
            if j*b>a*pos[j-1]:a,b=j,pos[j-1]
            j-=1
        total+=Fraction(a,b)
    return total
class Direct:
    def __init__(self,ov,cap=100):
        self.m=len(ov);self.q=len(ov[0]);self.cap=cap
        self.g=sum(o.shape[1] for o in ov)
        if self.g<=0 or not 0<cap<=self.q:raise ValueError('unsupported')
        self.pref={};self.cache={}
        for im,row in enumerate(ov):
            for j in np.flatnonzero(row.max(axis=1,initial=0)>=.5):
                keys=sorted(np.flatnonzero(row[j]>=.5),key=lambda t:(row[j,t],t),reverse=True)
                self.pref[im*self.q+j]=[[(t) for t in keys if row[j,t]>=cut] for cut in np.linspace(.5,.95,10)]
        self.relevant=np.zeros(self.m*self.q,bool)
        self.relevant[list(self.pref)]=True
    def greedy(self,ids):
        key=ids.tobytes()
        if key not in self.cache:
            ans=np.zeros((10,len(ids)),np.int32)
            taken=[set() for _ in range(10)]
            for j,d in enumerate(ids):
                for i,priority in enumerate(self.pref[d]):
                    for t in priority:
                        if t not in taken[i]:
                            ans[i,j]=t+1;taken[i].add(t);break
            self.cache[key]=ans
        return self.cache[key]
    def run(self,arm,s):
        r,h,_=arm
        a=r.astype(np.int64)
        for j in s:a+=h[j]
        ids=np.argsort(a,axis=1,kind='stable')[:,:self.cap]+self.q*np.arange(self.m)[:,None]
        local=np.zeros((10,self.m,self.cap),np.int32)
        use=self.relevant[ids]
        for i,row in enumerate(ids):
            if use[i].any():local[:,i,:][:,use[i]]=self.greedy(row[use[i]])
        order=np.lexsort((ids.ravel(),a.ravel()[ids.ravel()]))
        actions=local.reshape(10,-1)[:,order]
        t=actions>0
        score=sum(interp((np.flatnonzero(line)+1).tobytes(),self.g) for line in t)*Fraction(10,101)
        return score,ids.ravel()[order],t,actions
def effects(a):
    ss,sx,xs,xx=a
    z=((sx-ss)+(xx-xs))/2
    m=((xs-ss)+(xx-sx))/2
    return dict(ss=ss,sx=sx,xs=xs,xx=xx,D=xx-ss,CZ=z,CM=m,E=z-m,I=(xx-xs)-(sx-ss))
