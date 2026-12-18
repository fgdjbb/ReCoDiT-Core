"""Historical classwise/joint policy, pool-level interpolated AP and paired group draws."""
import ctypes
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.special import expit
from .operators import xyxy,iou

TH=np.linspace(.5,.95,10)
RECALL=np.linspace(0,1,101)

def native_library(path):
    lib=ctypes.CDLL(str(path))
    ptr=lambda dt: ndpointer(dt,flags='C_CONTIGUOUS')
    lib.match_all.argtypes=[ctypes.c_int]*2+[ptr('f8'),ptr('f8'),ptr('i1')]
    lib.paired_ap.argtypes=[ctypes.c_int]*3+[ptr('u2')]+[ptr('i4')]*4+[ptr('f8')]*2
    for k in ('match_all','paired_ap'): getattr(lib,k).restype=None
    return lib

def hits(ov,lib):
    from .contract import check
    check(ov.ndim==2 and max(ov.size,10*len(ov),ov.shape[1])<2**31 and ((ov>=0)&(ov<=1)).all(),'unsafe native IoU')
    from .contract import exact64
    ov=exact64(ov)
    h=np.zeros((10,len(ov)),dtype='i1')
    if lib is not None:
        lib.match_all(*ov.shape,np.ascontiguousarray(ov),TH,h)
    else:
        for j,threshold in enumerate(TH):
            used=np.zeros(ov.shape[1],dtype=bool)
            for i,over in enumerate(ov):
                valid=np.flatnonzero((over>=threshold)&~used)
                if valid.size:
                    # Native scorer selects the last eligible GT in an exact tie.
                    rev=valid[::-1];used[rev[np.argmax(over[rev])]]=True;h[j,i]=1
    return h

def weights_checked(weights,groups):
    w=np.asarray(weights)
    if w.ndim!=2 or not len(w) or w.shape[1]!=groups or not np.issubdtype(w.dtype,np.integer) or (w<0).any() or not np.all(w.sum(1)==groups):
        raise ValueError('invalid multinomial group weights')
    return np.ascontiguousarray(w,dtype='i4')

def evaluate(scores, overlaps, category=0, policy='classwise100', threshold=None, *, groups=None, weights=None, lib=None):
    ns=[];ss=[];hh=[]
    if policy not in ('classwise100','joint100','joint300'):raise ValueError('unknown scoring policy')
    for logits,over in zip(scores,overlaps,strict=True):
        from .contract import exact64
        logits=exact64(logits)
        v=logits[:,category]
        if policy=='classwise100':
            ids=np.argsort(-v,kind='stable')[:100]
        else:
            k=100 if policy=='joint100' else 300
            top=np.argsort(-logits.ravel(),kind='stable')[:k]
            ids=top[top%logits.shape[1]==category]//logits.shape[1]
        if threshold is not None: ids=ids[expit(v[ids].astype(float))>threshold]
        ns.append(over.shape[1]);ss.append(v[ids]);hh.append(hits(over[ids],lib))
    ng=int(sum(ns))
    if not ng: return dict(status='not estimable',reason='no eligible GT'),None
    scores_flat=np.concatenate(ss)
    order=np.argsort(-scores_flat,kind='stable')
    h=np.concatenate(hh,axis=1)[:,order]
    loc=[np.flatnonzero(row).astype('i4') for row in h]
    aps=[]
    for ix in loc:
        tp=np.arange(1,len(ix)+1)
        env=np.maximum.accumulate((tp/(ix+1))[::-1])[::-1]
        take=np.searchsorted(tp/ng,RECALL)
        aps.append(100*env[take[take<len(ix)]].sum()/101)
    result=dict(status='estimated',AP=float(np.mean(aps)),AP50=aps[0],AP75=aps[5],GT=ng,
                detections=len(order),per_image=len(order)/len(ns),recall50=len(loc[0])/ng,recall75=len(loc[5])/ng)
    if weights is None:return result,None
    labels,group=np.unique(groups,return_inverse=True)
    if len(group)!=len(ns) or len(labels)>65535:raise ValueError('invalid image group vector')
    w=weights_checked(weights,len(labels))
    gid=np.ascontiguousarray(np.repeat(group,[len(s) for s in ss])[order],dtype='u2')
    den=np.bincount(group,weights=ns,minlength=len(labels)).astype('i4')
    off=np.r_[0,np.cumsum([len(ix) for ix in loc])].astype('i4')
    draw=np.zeros((len(w),3))
    if lib is None:
        for j,group_weights in enumerate(w):
            denominator=int(group_weights@den)
            if not denominator:
                draw[j]=np.nan
                continue
            per_detection=group_weights[gid]
            ranks=np.cumsum(per_detection,dtype=np.int64)
            ap=[]
            for indices in loc:
                indices=indices[per_detection[indices]>0]
                tp=np.cumsum(per_detection[indices],dtype=np.int64)
                envelope=np.maximum.accumulate((tp/ranks[indices])[::-1])[::-1]
                bins=np.searchsorted(tp/denominator,RECALL)
                ap.append(100*envelope[bins[bins<len(indices)]].sum()/101)
            draw[j]=[np.mean(ap),ap[0],ap[5]]
        return result,draw
    lib.paired_ap(len(order),len(labels),len(w),gid,den,w,off,np.concatenate(loc),RECALL,draw)
    return result,draw

