"""Native-order geometric assignment and restricted output interventions."""
import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES = ('Stable','Switch','Gain','Loss','Neither')

from fractions import Fraction
from .contract import check, exact64

def xyxy(box):
    box=exact64(box)
    check(box.shape[-1:]==(4,) and (box[...,2:]>0).all(),'invalid cxcywh')
    with np.errstate(over='ignore',under='ignore'):
        lo=box[...,:2]-box[...,2:]/2
        hi=box[...,:2]+box[...,2:]/2
    check(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo<hi).all(),'unrepresentable corners')
    return np.concatenate((lo,hi),-1)

_CUTS=np.linspace(.5,.95,10)
def _ratio(x,y):
    a,b=([Fraction(float(t)) for t in z] for z in (x,y))
    def area(z):return (z[2]-z[0])*(z[3]-z[1])
    w,h=(max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in (0,1))
    u=w*h
    r=u/(area(a)+area(b)-u)
    v=float(r)
    # Preserve inclusive binary64 thresholds if rounding would create an edge.
    if v in _CUTS and Fraction(v)>r:v=np.nextafter(v,0.)
    return v

def iou(box,gt):
    box,gt=map(exact64,(box,gt))
    for v in (box,gt):
        check(v.ndim==2 and v.shape[1]==4 and (v[:,2:]>v[:,:2]).all(),'invalid xyxy')
    with np.errstate(all='ignore'):
        wh=np.maximum(0,np.minimum(box[:,None,2:],gt[:,2:])-np.maximum(box[:,None,:2],gt[:,:2]))
        inter=wh.prod(-1)
        x,y=((v[:,2:]-v[:,:2]).prod(-1) for v in (box,gt))
        union=x[:,None]+y-inter
        z=inter/union
        tiny=np.finfo(float).tiny
        danger=(~np.isfinite(union))|(~np.isfinite(z))|(z<0)|(z>1)|(x[:,None]<tiny)|(y<tiny)
        danger|=(inter<tiny)&(wh>0).all(-1)
        danger|=(z>.49)&(z<.96)&(abs(20*z-np.rint(20*z))<1e-11)
    for i,j in zip(*np.nonzero(danger)):
        z[i,j]=_ratio(box[i],gt[j])
    check(np.isfinite(z).all() and ((z>=0)&(z<=1)).all(),'unrepresentable IoU')
    return z

def assignment(overlap, threshold):
    if not 0 < threshold <= 1:
        raise ValueError('correspondence threshold must be in (0,1]')
    valid = overlap >= threshold
    gt, slot = linear_sum_assignment(np.where(valid, valid.shape[1]+1+overlap, 0).T, maximize=True)
    keep = valid[slot,gt]
    matched = np.full(len(overlap), -1, dtype=int)
    matched[slot[keep]] = gt[keep]
    return matched

def correspondence(parent_boxes, fine_boxes, gt, threshold=.5):
    a,b = (assignment(iou(xyxy(x),gt),threshold) for x in (parent_boxes,fine_boxes))
    mask = np.select([(a>=0)&(a==b),(a>=0)&(b>=0),(a<0)&(b>=0),a>=0],range(4),4)
    return mask,a,b

def exchange(parent, fine, mask, box='P', score='F', background='P'):
    if mask.dtype != bool or mask.shape != parent.shape[:-1] or parent.shape != fine.shape:
        raise ValueError('invalid support dimensions or dtype')
    check(parent.dtype==fine.dtype,'mixed bank exchange')
    exact64(parent)
    exact64(fine)
    choices = {'P':parent,'F':fine}
    out = choices[background].copy()
    out[..., :4][mask] = choices[box][..., :4][mask]
    out[..., 4:][mask] = choices[score][..., 4:][mask]
    return out

def factorial(cells):
    if set(cells) != {'00','01','10','11'}:
        raise ValueError('four identified factorial cells required')
    a,b,c,d = (cells[k] for k in ('00','01','10','11'))
    return dict(cells=cells, column_on_first_row=b-a,column_on_second_row=d-c,
                row_on_first_column=c-a,row_on_second_column=d-b,interaction=d-c-b+a)

def stages(values):
    x=np.asarray(values,float)
    if x.shape!=(3,3) or not np.isfinite(x).all(): raise ValueError('complete finite P/M/F matrix required')
    adjacent=np.diff(np.diff(x,axis=0),axis=1)
    return dict(absolute=x.tolist(),row_steps=np.diff(x,axis=1).tolist(),column_steps=np.diff(x,axis=0).tolist(),
                residual=(x-x.mean(0)-x.mean(1)[:,None]+x.mean()).tolist(),adjacent=adjacent.tolist(),
                late_minus_early=float(adjacent[1,1]-adjacent[0,0]))

