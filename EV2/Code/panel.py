from data import *
from scipy.optimize import linear_sum_assignment
from recodit.operators import assignment,xyxy
from recodit import contract
from recodit.shared_batches import make_ranks
from time import perf_counter as clock
import independent
ARMS=['SS','SX','XS','XX']
def source(code,idx,cat,rows):
 d=Path('FrozenOutputs')/code
 sc=np.load(d/'scores.npy',mmap_mode='r')[list(CATS).index(cat)]
 b=np.load(d/'boxes.npy',mmap_mode='r')[idx].astype(float)
 b*=np.array([[int(rows[j][k]) for k in ('width','height')]*2 for j in idx])[:,None,:]
 return np.concatenate([b,sc[idx,:,None]],axis=-1),np.array(sc[200:456]).reshape(16,16,-1)
def ordinals(x):
 return np.argsort(np.argsort(-x,kind='stable'),kind='stable')
def prepare(fam,cat,panel='val',write=False):
 time=clock(); rows=read('EV2_FROZEN_SPLITS.csv')
 tag='dev' if panel=='dev' else 'val'
 ann=defaultdict(list);gt=[];sel=[];ids=[];byid={}
 for a in sorted(json.loads(Path('Assets/'+tag+'_ordinary_input.json').read_text()),key=lambda a:a['id']):
  if a['category_id']==CATS[cat]:ann[a['image_id']].append(a)
 for j,row in enumerate(rows):
  if row['split']!=tag or panel=='unseen' and int(row['ev1']):continue
  i=int(row['image']);valid=[]
  for a in ann[i]:
   x,y,w,h=a['bbox']
   if (a.get('iscrowd') or a.get('ignore') or not all(map(math.isfinite,[x,y,w,h,a['area']])) or min(w,h,a['area'])<=0 or min(x,y)<0 or x+w>int(row['width'])+1.e-6 or y+h>int(row['height'])+1.e-6):break
   valid.append((a['id'],[x,y,x+w,y+h]))
  else:
   sel.append(j);ids.append(i);gt.append(np.array([v for a,v in valid],float).reshape(-1,4));byid[i,cat]=([a for a,v in valid],gt[-1])
 if tag=='val':
  approved={int(t['image']) for t in read('EV2_IMAGE_COVERAGE_AUDIT.csv') if t['category']==cat and int(t['eligible'])}
  assert set(ids)==approved.intersection(int(z['image']) for z in rows if z['split']=='val' and (panel!='unseen' or not int(z['ev1'])))
 banks,refs=zip(*(source(code,sel,cat,rows) for code in FAMS[fam]))
 q=banks[0].shape[1];assert q==(900 if fam=='DINO' else 300)
 contract.raw(banks,gt,refs,100,3,contract.ordinary(banks[0],gt))
 assert all(x.shape==(16,16,q) for x in refs)
 prep=clock()-time;time=clock()
 ovs=[[iou(xyxy(x[:,:4]),g) for x,g in zip(bank,gt)] for bank in banks]
 for x,v in zip(banks,ovs):
  for a,b in zip(v,independent.overlap(x,gt)):assert np.array_equal(a,b)
 all_rows=[];linked=[];links=defaultdict(list)
 for j,i in enumerate(ids):
  a,b=([*assignment(v[j],.5)] for v in ovs)
  a,b=({int(g):q for q,g in enumerate(ass) if g>=0} for ass in (a,b))
  ra,rb=(ordinals(x[j,:,4]) for x in banks)
  for g,aid in enumerate(byid[i,cat][0]):
   entry=dict(area_box=float(np.prod(gt[j][g,2:]-gt[j][g,:2])),image=i,index=j,annotation=aid,slot_A=a.get(g),slot_B=b.get(g),status='unlinked')
   all_rows.append(entry)
   if g not in a or g not in b:continue
   p,z=a[g],b[g];diff=int(rb[z])-int(ra[p])
   entry.update(iou_A=ovs[0][j][p,g],iou_B=ovs[1][j][z,g],rank_A=ra[p],rank_B=rb[z],delta=diff/(q-1),absolute=abs(diff)/(q-1),competitors=int((ovs[0][j][:,g]>=.5).sum()-1),score_A=banks[0][j,p,4],score_B=banks[1][j,z,4])
   links[i].append(entry);linked.append(entry)
 file=Path('Protocols')/f'cut_{fam}_{cat}.txt'
 if panel=='dev':
  assert linked, 'No development links'
  cut=float(np.median([u['absolute'] for u in linked]))
  if file.exists():assert float(file.read_text())==cut
  elif write:file.write_text(str(cut))
 else:cut=float(file.read_text())
 for u in linked:u['stratum']='s' if u['absolute']<=cut else 'x'
 pairs=[];mapping=[]
 for j,i in enumerate(ids):
  left,right=([v for v in links[i] if v['stratum']==c] for c in ['s','x'])
  cols=[[],[],[],[]];mapping.append(cols)
  if not left or not right:
   for v in links[i]:v['status']='no_opposite'
   continue
  dist=np.array([[max(abs(u[k]-v[k]) for k in ['iou_A','iou_B']) for v in right] for u in left])
  for side,mat in [(left,dist),(right,dist.T)]:
   for v,row in zip(side,mat):v['status']='assignment_conflict' if min(row)<=.1 else 'caliper'
  for s,x in zip(*linear_sum_assignment(np.where(dist<=.1,dist,len(links[i])+1))):
   if dist[s,x]>.1:continue
   l,r=left[s],right[x]
   for u in [l,r]:u.update(status='matched',pair=len(pairs))
   pq=[l['slot_A'],l['slot_B'],r['slot_A'],r['slot_B']]
   for col,slot in zip(cols,pq):col.append(slot)
   pairs.append(dict(pair=len(pairs),image=i,s=l['annotation'],x=r['annotation'],p_s=pq[0],z_s=pq[1],p_x=pq[2],z_x=pq[3],distance=dist[s,x]))
  assert len(set(cols[0]+cols[2]))==len(set(cols[1]+cols[3]))==2*len(cols[0])
 summary=dict(family=fam,panel=panel,category=cat,images=len(ids),negative=sum(len(g)==0 for g in gt),gt=sum(map(len,gt)),eligible=len(linked),cut=cut,pairs=len(pairs),participating=len(set(v['image'] for v in pairs)),retention=2*len(pairs)/max(1,len(linked)),candidates=q*len(ids))
 for c in ['s','x']:
  sub=[u for u in linked if u['stratum']==c];summary[c]=len(sub);summary['retained_'+c]=len(pairs)/max(1,len(sub))
  for key in ('iou_A','iou_B','delta','absolute','competitors','area_box','score_A','score_B','rank_A','rank_B'):
   if pairs:summary[c+'_'+key]=np.mean([v[key] for v in sub if v['status']=='matched'])
 for k in ['unlinked','no_opposite','assignment_conflict','caliper']:summary[k]=sum(v['status']==k for v in all_rows)
 stem=f'Supports/{fam}_{panel}_{cat}'
 if write:
  save(stem+'_objects.csv',all_rows);save(stem+'_stats.csv',[summary])
  if pairs:save(stem+'_pairs.csv',pairs)
 else:
  old=read(stem+'_stats.csv')[0];assert all(old[k]==str(v) for k,v in summary.items())
  if pairs:assert read(stem+'_pairs.csv')==[{k:str(v) for k,v in row.items()} for row in pairs]
 if write:print(fam,panel,cat,'images',len(ids),'cut',cut,'links',len(linked),'pairs',len(pairs),'images with pairs',summary['participating'],flush=True)
 return dict(fam=fam,panel=panel,cat=cat,ids=ids,gt=gt,banks=banks,refs=refs,ovs=ovs,mapping=mapping,summary=summary,prep_s=prep,pairing_s=clock()-time)
def ranks(d,large=False):
 pairs=[]
 for x,y in zip(d['banks'],d['refs']):
  if large:y=y.reshape(32,8,-1)
  r,h=make_ranks(x[...,4],y)
  u,v=independent.source(x[...,4],y)
  assert np.array_equal(r,u) and np.array_equal(h,v)
  ix=np.argsort(r.ravel())
  assert np.array_equal(r.ravel()[ix],np.arange(r.size))
  assert all((np.diff(a.ravel()[ix])>=0).all() for a in h)
  pairs.append((r,h,u,v))
  del r,h,u,v
 return pairs
def exchange(ab,mapping,arm,j):
 (ar,ah,ur,uh),(br,bh,vr,vh)=ab
 dst,src=(0 if arm[0]=='S' else 2),(1 if arm[1]=='S' else 3)
 r,h,mask=ar.copy(),ah[:j].copy(),np.zeros_like(ar,bool)
 a,b=ur.copy(),uh[:j].copy()
 for i,cols in enumerate(mapping):
  x,y=cols[dst],cols[src]
  if not x:continue
  assert len(set(x))==len(set(y))==len(x)==len(y)
  r[i,x]=br[i,y];h[:,i,x]=bh[:j,i,y];mask[i,x]=True
  for p,q in zip(x,y,strict=True):a[i,p]=vr[i,q];b[:,i,p]=vh[:j,i,q]
 assert np.array_equal(a,r) and np.array_equal(b,h)
 return (r,h,mask),(a,b,mask)
if __name__=='__main__':
 fam=sys.argv[1]
 for code in FAMS[fam]:
  for item in read(f'Assets/index_{code}.csv'):assert sha(Path('FrozenOutputs')/code/item['name'])==item['sha256']
 for t in ('dev','val','unseen'):
  for cat in list(CATS)[:1 if t=='unseen' else len(CATS)] if len(sys.argv)<3 else sys.argv[2:]:
   prepare(fam,cat,t,True)
  if t=='dev':save(f'Protocols/{fam}_cuts.csv',[dict(category=c,sha256=sha(c)) for c in sorted(Path('Protocols').glob('cut_'+fam+'_*.txt'))])
