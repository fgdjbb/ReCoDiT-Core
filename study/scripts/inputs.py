"""Independent data path. All input arrays stay in the source tree, opened read-only."""
from pathlib import Path
from fractions import Fraction as F
import json, csv, os, time, math, itertools, hashlib
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
if not __debug__: raise RuntimeError('Assertions required')
def check():
 if Path('STOP').exists(): raise SystemExit('Local stop requested')
ROOT=Path(os.environ.get('O',Path.cwd().parent))
EV2=Path(os.getenv('EV2_ROOT', ROOT/'EV2')).resolve()
EV1=ROOT/'ReCoDiT_EV1_External_Validation'
IDS=dict(zip(['Car','Person','Chair','Bicycle','Motorcycle','Bus','Truck','Dog','Bottle','Dining table'],[3,1,62,2,4,6,8,18,44,67]))
MODELS={'RT':['R18','R34'],'DINO':['0011','0033']}
ARMS=['SS','SX','XS','XX']
TH=np.linspace(.50,.95,10)
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 rows=list(rows)
 assert len(rows)>0,p
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  w.writeheader();w.writerows(rows)
def subs(n=16,b=3):return itertools.chain.from_iterable(itertools.combinations(range(n),s) for s in range(b+1))
def hist(ver,fam,panel,cat,k,domain=697):
 if ver==1:return EV1/'Certificates'/f'{panel}_{cat}_{k}'
 return EV2/'Certificates'/f'{fam}_{panel}_{cat.replace(" ","-")}_{k}_{domain}'
def ranks(sc):
 # Descending source, physical address order within a tie.
 idx=np.argsort(-sc.ravel(),kind='stable')
 r=np.empty(sc.size,'i4');r[idx]=np.arange(len(idx))
 return r.reshape(sc.shape)
def geom(box,g):
 # Inputs are scaled centers and side lengths. Recompute near cuts on dyadic corners.
 lo=box[:,:2]-box[:,2:]*.5;hi=box[:,:2]+box[:,2:]*.5
 assert np.all(hi>lo)
 w=np.minimum(hi[:,None,:],g[None,:,2:])-np.maximum(lo[:,None,:],g[None,:,:2])
 common=np.maximum(0,w).prod(2)
 out=common/((hi-lo).prod(1)[:,None]+np.prod(g[:,2:]-g[:,:2],axis=1)-common)
 for i,j in zip(*np.nonzero((out>.49)&(out<.96)&(np.abs(out*20-np.round(out*20))<2.e-11))):
  aa=list(map(F,np.r_[lo[i],hi[i]]));bb=list(map(F,g[j]))
  area=lambda x:(x[2]-x[0])*(x[3]-x[1])
  ab=math.prod(min(aa[d+2],bb[d+2])-max(aa[d],bb[d]) for d in range(2))
  u=ab/(area(aa)+area(bb)-ab);v=float(u)
  out[i,j]=np.nextafter(v,0) if v in TH and F(v)>u else v
 assert np.isfinite(out).all()
 return out
def pairs_for(ovs,sc,gt,ids,ann,cut=None):
 links=defaultdict(list);nA=nB=0;q=sc[0].shape[1]
 for i,g in enumerate(gt):
  if not len(g):continue
  mats=[v[i] for v in ovs];m=[];loc=[]
  for z,x in zip(mats,sc):
   # Bonus exceeds the maximum sum of IoUs for every competing alternative.
   a,b=lsa(np.where(z.T>=.50,(len(g)+1)+z.T,0.),maximize=True)
   m.append({t:j for t,j in zip(a,b) if z[j,t]>=.50});loc.append(ranks(x[i]))
  nA+=len(m[0]);nB+=len(m[1])
  for t in sorted(m[0].keys()&m[1].keys()):
   p=m[0][t];z=m[1][t]
   delta=abs(int(loc[0][p])-int(loc[1][z]))/(q-1)
   links[i].append((p,z,ann[i][t],delta,mats[0][p,t],mats[1][z,t]))
 linked=sum(map(len,links.values()))
 if cut is None:cut=float(np.median([u[3] for v in links.values() for u in v]))
 pairs=[]
 for i,us in links.items():
  s=[t for t in us if t[3]<=cut];x=[t for t in us if t[3]>cut]
  if not s or not x:continue
  cost=np.max(np.abs(np.asarray(s)[:,None,4:]-np.asarray(x)[None,:,4:]),axis=2)
  for a,b in zip(*lsa(np.where(cost<=.1,cost,len(us)+1))):
   if cost[a,b]<=.1:
    l,r=s[a],x[b];pairs.append((i,l[0],l[1],r[0],r[1],l[2],r[2]))
 return dict(images=len(ids),negative=sum(not len(g) for g in gt),gt=sum(map(len,gt)),located_A=nA,located_B=nB,eligible=linked,cut=cut,pairs=len(pairs),participating=len({p[0] for p in pairs}),same_address=sum(t[0]==t[1] for v in links.values() for t in v)),np.array(pairs,dtype='i8').reshape(-1,7)
def load(ver=2,fam='RT',cat='Truck',panel='val',reverse=False,raw=False):
 check();t=time.perf_counter()
 assert not (ver==1 and fam!='DINO')
 rows=read((EV2 if ver==2 else EV1)/f'EV{ver}_FROZEN_SPLITS.csv')
 codes=MODELS[fam];idx=list(IDS).index(cat)
 data=EV2/'Assets'/('dev_ordinary_input.json' if ver==2 and panel=='dev' else 'val_ordinary_input.json')
 labels=defaultdict(list)
 for a in json.loads(data.read_text()):
  if a['category_id']==IDS[cat]:labels[a['image_id']].append(a)
 wh={int(r['image']):[int(r[c]) for c in ('width','height')] for r in (rows if ver==2 else read(EV2/'EV2_FROZEN_SPLITS.csv'))}
 ids=[];gt=[];ann=[];ix=[]
 for j,r in enumerate(rows):
  if r['split']!=('val' if panel=='unseen' else panel) or panel=='unseen' and int(r['ev1']):continue
  im=int(r['image']);g=[];aids=[]
  width,height=wh[im]
  for a in sorted(labels[im],key=lambda x:x['id']):
   x,y,w,h=a['bbox']
   if a.get('iscrowd') or a.get('ignore') or min(w,h,a['area'])<=0 or min(x,y)<0 or x+w>width+1e-6 or y+h>height+1e-6 or not np.isfinite([x,y,w,h,a['area']]).all():break
   g.append([x,y,x+w,y+h]);aids.append(a['id'])
  else:
   ids.append(im);gt.append(np.asarray(g,dtype='f8').reshape(-1,4));ann.append(aids);ix.append(j if ver==2 else int(r['index']))
 if ver==2 and panel=='val':
  assert ids==sorted(int(r['image']) for r in read(EV2/'EV2_IMAGE_COVERAGE_AUDIT.csv') if r['category']==cat and int(r['eligible']))
 xywh=np.array([wh[i]*2 for i in ids])[:,None]
 sc=[];ref=[];ovs=[];boxes=[]
 for code in codes:
  if ver==2:
   d=EV2/'FrozenOutputs'/code
   scores=np.load(d/'scores.npy',mmap_mode='r')[idx]
   s=scores[ix];pool=scores[[j for j,r in enumerate(rows) if r['split']=='ref']]
   b=np.load(d/'boxes.npy',mmap_mode='r')[ix]
  else:
   d=EV1/'FrozenOutputs'
   with np.load(d/f'{panel}_{code}.npz') as a:
    assert list(a['images'][ix])==ids and a['categories'][idx]==IDS[cat]
    b=a['pred_boxes'][ix];s=a['class_scores'][ix,:,idx]
   tag='pilot_ref' if panel=='dev' else 'final_ref'
   with np.load(d/f'{tag}_{code}.npz') as a:pool=a['class_scores'][:,:,idx]
  assert len(pool) in (128,256) and np.isfinite(s).all() and np.isfinite(pool).all()
  b=b.astype('f8')*xywh
  sc.append(s.astype('f8'));ref.append(pool.astype('f8'))
  if raw:boxes.append(b)
  ovs.append([geom(z,g) if len(g) else np.empty((len(z),0)) for z,g in zip(b,gt)])
 if reverse:sc.reverse();ref.reverse();ovs.reverse();boxes.reverse()
 if ver==2:
  stem=EV2/'Supports'/f'{fam}_{panel}_{cat}';cut=float((EV2/'Protocols'/f'cut_{fam}_{cat}.txt').read_text())
 else:
  stem=EV1/'Supports'/f'{panel}_{cat}';cut=float(read(EV1/'Supports'/f'dev_{cat}_stats.csv')[0]['cut'])
 stat,pairs=pairs_for(ovs,sc,gt,ids,ann,None if panel=='dev' else cut)
 assert stat['cut']==cut
 old=read(f'{stem}_stats.csv')[0]
 for k,v in stat.items():
  if k in old:assert float(old[k])==v,(stem,k,v,old[k])
 if len(pairs):
  old=read(f'{stem}_pairs.csv')
  fields='image z_s p_s z_x p_x s x' if reverse else 'image p_s z_s p_x z_x s x'
  assert [[int(u[k]) for k in fields.split()] for u in old]==[[ids[i],*rest] for i,*rest in pairs]
 return dict(meta=dict(ver=ver,fam=fam,cat=cat,panel=panel,reverse=int(reverse)),stat=stat,sc=sc,ref=ref,ovs=ovs,pairs=pairs,gt=gt,ids=ids,ann=ann,boxes=boxes,prep_s=time.perf_counter()-t)
def index_pair(pairs,q,arm):
 base=pairs[:,0]*q
 return base+pairs[:,1 if arm[0]=='S' else 3],base+pairs[:,2 if arm[1]=='S' else 4]
def rank_at(x,pool,S,n=16):
 r=ranks(x)
 if len(S):
  y=np.sort(pool.reshape(n,-1)[list(S)].ravel())
  r+=len(y)-np.searchsorted(y,x,side='right')
 return r
def mix(d,arm,S=(),n=16):
 a,b=[rank_at(x,y,S,n) for x,y in zip(d['sc'],d['ref'])]
 dst,src=index_pair(d['pairs'],a.shape[1],arm)
 a.flat[dst]=b.flat[src]
 return a
