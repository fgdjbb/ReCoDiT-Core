import numpy as np
from scipy.optimize import linear_sum_assignment
from recodit.operators import iou,xyxy,assignment
from recodit.shared_batches import make_ranks
def invert(overlap):
    assigned=assignment(overlap,.5)
    gt2slot=np.full(overlap.shape[1],-1,dtype=np.int64)
    slots=np.flatnonzero(assigned>=0)
    gt2slot[assigned[slots]]=slots
    return gt2slot


def destinations(ov0,ov1):
    a,b=invert(ov0),invert(ov1)
    ok=(a>=0)&(b>=0)
    same=np.flatnonzero(ok&(a==b))
    cross=np.flatnonzero(ok&(a!=b))
    if not same.size or not cross.size:
        return (np.array([],dtype=int),)*4
    quality=np.stack([ov0[a[ok],np.flatnonzero(ok)],ov1[b[ok],np.flatnonzero(ok)]],axis=1)
    p=quality[a[ok]==b[ok]]
    q=quality[a[ok]!=b[ok]]
    dist=np.max(abs(p[:,None]-q[None,:]),axis=-1)
    valid=dist<=.10
    i,j=linear_sum_assignment(np.where(valid,dist,10000.))
    sm=same[i[valid[i,j]]]
    cr=cross[j[valid[i,j]]]
    return a[sm],b[sm],a[cr],b[cr]


def build_arms(receiver, donor, receiver_references, donor_references, ov0, ov1):
    """Make the paired same-slot and cross-slot score arms from fixed rosters."""
    maps=[destinations(oa,ob) for oa,ob in zip(ov0,ov1,strict=True)]
    ra,ha=make_ranks(receiver,receiver_references)
    rb,hb=make_ranks(donor,donor_references)
    arms=[]
    for target in (0,2):
        r,h=ra.copy(),ha.copy()
        t=np.zeros_like(r,dtype=bool)
        for n,item in enumerate(maps):
            dst,src=item[target:target+2]
            r[n,dst]=rb[n,src]
            h[:,n,dst]=hb[:,n,src]
            t[n,dst]=True
        arms.append((r,h,t))
    return (ra,ha),arms,maps

def fixture():
    rng = np.random.default_rng(1079)
    images, slots, days = 8, 110, 19
    receiver = np.tile((0.85, .85, .12, .12), (images, slots, 1))
    receiver[:, :5] = [(0.20, .30, .22, .25), (.31, .30, .22, .25),
                        (.65, .65, .12, .12), (.255, .30, .22, .25),
                        (.75, .23, .12, .12)]
    donor = receiver.copy()
    donor[:, [1, 2]] = receiver[:, [2, 1]]
    gt = [xyxy(boxes[:2]) for boxes in receiver]
    geometry = [[iou(xyxy(row), target) for row, target in zip(boxes, gt, strict=True)]
                for boxes in (receiver, donor)]
    anchor_scores = rng.normal(-2., .75, (2, images, slots))
    anchor_scores[0, :, :5] += [1.0, 1.1, .4, .7, .9]
    anchor_scores[1, :, :5] += [4.0, .4, -1.0, 1.0, 1.0]
    ref_sizes = [slots * (1 + (i % 3)) for i in range(days)]
    ref = [[rng.normal(-2., .8, size) for size in ref_sizes] for _ in range(2)]
    _, arms, matches = build_arms(*anchor_scores, *ref, *geometry)
    assert all(len(match[0]) == len(match[2]) == 1 for match in matches)
    assert any((row[3] > .5).sum() > 1 for row in geometry[0])
    order = tuple(sorted(range(days), key=lambda i: (-ref_sizes[i], i)))
    return arms, geometry[0], receiver, gt, order


