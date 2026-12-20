"""Actual COCOeval matching with deterministic ordinal keys. In-memory input, no event export."""
from native import *
from decide import *
from floating import fvalue
from contextlib import redirect_stdout
import io,gc
P=Path('data/api')
def reference(d):
 a=COCO();aa=[]
 for im,labs,rects in zip(d['ids'],d['ann'],d['gt']):
  for idx,(x,y,u,v) in zip(labs,rects):
   aa.append(dict(id=int(idx),image_id=im,category_id=1,bbox=[x,y,u-x,v-y],area=(u-x)*(v-y),iscrowd=0))
 assert all(x['id']>0 for x in aa)
 a.dataset=dict(images=[dict(id=t) for t in d['ids']],categories=[dict(id=1,name='selected')],annotations=aa,info={})
 a.createIndex()
 return a
def plug(d,ar,s):
 # Build concatenated lists, stable two-key global order. No searchsorted or rank_at.
 ranks=[]
 for v,pool in zip(d['sc'],d['ref']):
  u=pool.reshape(16,-1)[list(s)].flatten() if s else np.empty(0)
  z=np.r_[v.ravel(),u]
  q=np.argsort(np.argsort(-z,kind='stable'))
  ranks.append(q[:v.size].reshape(v.shape))
 a,b=ranks
 if ar!='base':
  for i,sa,sb,xa,xb,_,_ in d['pairs']:
   a[i,sa if ar[0]=='S' else xa]=b[i,sb if ar[1]=='S' else xb]
 return a
def api(d,g,rank,k):
 m,q=rank.shape;rows=np.argsort(rank,axis=1,kind='stable')[:,:k]
 flat=rows+np.arange(m)[:,None]*q
 scores=-(rank.ravel()[flat].astype('i8')*(rank.size+1)+flat)
 assert np.abs(scores).max()<2**53
 bb=d['boxes'][0].reshape(-1,4)[flat];bb[:,:,:2]-=bb[:,:,2:]*.5
 inp=np.empty((m,k,7));inp[:,:,0]=np.array(d['ids'])[:,None];inp[:,:,1:5]=bb;inp[:,:,5]=scores;inp[:,:,6]=1
 res=g.loadRes(inp.reshape(-1,7))
 e=COCOeval(g,res,'bbox')
 e.params.maxDets=[k];e.params.areaRng=[[0,1e12]];e.params.areaRngLbl=['all']
 e.evaluate();e.accumulate()
 sw=e.eval['precision'][:,:,0,0,0]*100
 assert (sw>=0).all()
 ids=np.argsort(-np.concatenate([a['dtScores'] for a in e.evalImgs]),kind='stable')
 assert np.array_equal(np.concatenate([a['dtScores'] for a in e.evalImgs])[ids],np.sort(scores.ravel())[::-1])
 assert not any(a['dtIgnore'].any() for a in e.evalImgs)
 mat=np.hstack([a['dtMatches'] for a in e.evalImgs])[:,ids]>0
 y=F(0);G=d['stat']['gt'];events=[]
 for hit in mat:
  seq=np.flatnonzero(hit)+1;events.append(seq)
  peak=F(0);curve=[peak]*(len(seq)+1)
  for j in range(len(seq),0,-1):
   peak=max(peak,F(j,int(seq[j-1])));curve[j]=peak
  y+=sum((curve[t] if t<=len(seq) else F(0) for t in [max(1,(i*G+99)//100) for i in range(101)]),F(0))
 return y*F(10,101),sw.mean(),events
