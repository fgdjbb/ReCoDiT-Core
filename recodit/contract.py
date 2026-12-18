"""Ordinary fixed-length two-source interface. No auto-repair."""
import numpy as np
class Rejected(ValueError):
    def __init__(self,state,reason):
        self.state=state
        super().__init__(state+' '+reason)
def check(ok,reason,state='INVALID'):
    if not ok: raise Rejected(state,reason)
def exact64(a):
    """Allow only explicit homogeneous arrays with exactly representable values."""
    check(type(a) is np.ndarray and (a.dtype.kind in 'iu' and a.itemsize<=8 or
          a.dtype.kind=='f' and a.itemsize in (4,8)), 'explicit score/coordinate dtype')
    check(np.isfinite(a).all(),'nonfinite')
    out=a.astype(np.float64,copy=False)
    if a.dtype.kind in 'iu':
        with np.errstate(invalid='ignore',over='ignore'):
            check(np.array_equal(out.astype(a.dtype),a),'lossy integer conversion')
    return out
def extent(n,total):
    check(0<n and 0<=total<2**31 and (int(total)+1)*int(n)<2**63,'rank or encoded key overflow','FALLBACK_REQUIRED')
def index(x):
    return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))
def metadata(meta,n,g):
    required={'anchor','ignore','crowd','contract','ids','gt_ids','images','tie','format'}
    check(meta is not None and required<=meta.keys(),'explicit ordinary GT attestation required','MISSING_METADATA')
    check(type(meta['anchor']) is tuple and len(meta['anchor'])==2 and all(a is True for a in meta['anchor']) and meta['ignore'] is False and meta['crowd'] is False,'unprotected, ignored or crowd','UNSUPPORTED')
    check(meta['format']=='cxcywh/xyxy' and meta['tie']=='image-slot' and meta['contract'] in ('R','C'),'protocol','UNSUPPORTED')
    for k,m in [('ids',n),('gt_ids',g),('images',len(meta['images']))]:
        a=np.asarray(meta[k])
        check(a.dtype.kind in 'iu' and np.array_equal(a,np.arange(m)),k+' must be canonical and unique')
def ordinary(x,gt,contract='R'):
    return dict(anchor=(True,True),ignore=False,crowd=False,contract=contract,tie='image-slot',format='cxcywh/xyxy',
                ids=np.arange(x.shape[0]*x.shape[1]),gt_ids=np.arange(sum(map(len,gt))),images=np.arange(len(gt)))
def raw(banks,gt,refs,cap,budget,meta):
    check(len(banks)==len(refs)==2,'two origins')
    x,y=banks
    check(all(type(a) is np.ndarray for a in banks),"explicit array banks")
    check(x.shape==y.shape and x.ndim==3 and x.shape[2]==5 and len(gt)==len(x)>0,'bank shape')
    m,q=x.shape[:2]
    g=sum(map(len,gt))
    metadata(meta,m*q,g)
    check(len(meta['images'])==m and index(cap) and 0<cap<=q,'images or K')
    check(g>0,'no GT','UNSUPPORTED')
    for b in banks:
        z=exact64(b)
        check((z[...,2:4]>0).all() and (abs(z[...,:4])<=1e4).all(),'scores or cxcywh')
        from .operators import xyxy
        xyxy(z[...,:4])
    for a in gt:
        a=exact64(a)
        check(a.shape==(len(a),4) and np.isfinite(a).all() and (abs(a)<=1e4).all() and (a[:,2:]>a[:,:2]).all(),'GT')
    j=len(refs[0])
    check(j==len(refs[1]) and index(budget) and 0<=budget<=j and j>0,'batch count or budget')
    for a,b in zip(*refs):
        a,b=exact64(a),exact64(b)
        check(a.shape==b.shape and a.ndim==2 and a.shape[1]==q and len(a)>0 and np.isfinite(a).all() and np.isfinite(b).all(),'batch members or lengths')
    extent(m*q,m*q+sum(a.size for a in refs[0]))
    if meta['contract']=='C':
        check(max(g,m*int(cap))<2**53 and cap==100 and all(((v[:,2:]-v[:,:2]).prod(1)<=1e10).all() for v in map(exact64,gt)),'C accumulation scope','UNSUPPORTED')
def arm_check(arm,ov,free,budget,included,cap):
    r,h,o=arm
    check(r.ndim==2 and r.size>0 and r.dtype.kind in 'iu' and h.dtype.kind in 'iu' and h.shape==(len(h),*r.shape) and o.shape==r.shape and o.dtype==bool,'arm')
    check(index(cap) and 0<cap<=r.shape[1] and len(ov)==len(r),'K or images')
    js=tuple(free)+tuple(included)
    check(all(index(j) and 0<=j<len(h) for j in js) and len(set(js))==len(js) and index(budget) and len(included)<=budget<=len(h),'branch')
    check((r>=0).all() and (h>=0).all(),'negative rank or count')
    extent(r.size,int(r.max())+sum(int(d.max()) for d in h))
    for v in ov:
        exact64(v)
        check(v.ndim==2 and len(v)==r.shape[1] and ((0<=v)&(v<=1)).all() and v.size<2**31,'IoU matrix')
    check(sum(v.shape[1] for v in ov)>0,'no GT','UNSUPPORTED')
    for source in (False,True):
        idx=np.flatnonzero(o.ravel()==source)
        idx=idx[np.argsort(r.ravel()[idx],kind='stable')]
        for d in h:
            s=d.ravel()[idx]
            check((s[1:]>=s[:-1]).all(),'nonmonotone within-origin source contributions','UNSUPPORTED')
