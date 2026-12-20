"""C = A with B's final classification readout. Geometry/support held fixed."""
from modules import *
from sparse import Sparse
from cache import *
@torch.inference_mode()
def replay(fam):
 rt=fam=='RT';root=install(fam);st=time.perf_counter()
 (a,post),(b,_)= [model_for(root,fam,c) for c in MODELS[fam]]
 rows=read(EV2/'EV2_FROZEN_SPLITS.csv')[200:712]
 assert [r['split'] for r in rows]==['ref']*256+['val']*256
 z=[ZipFile(COCO17/f'{group}2017.zip') for group in ['train','val']]
 ids=np.array([int(x['id']) for x in read(EV2/'Assets/categories.csv')]) if rt else np.arange(91)
 cats=[list(ids).index(j) for j in IDS.values()]
 gt=ground();bb=np.load(EV2/'FrozenOutputs'/MODELS[fam][0]/'boxes.npy',mmap_mode='r')
 labels=[];values=[];boxes=[];p=[]
 with switched(fam,a,b,'cls'):
  for j,r in enumerate(rows):
   if j%64==0:check();print('forward',fam,j,round(time.perf_counter()-st,3),flush=True)
   raw=z[int(j>=256)].read(r['member'])
   assert hashlib.sha256(raw).hexdigest()==r['sha256']
   im=Image.open(io.BytesIO(raw)).convert('RGB');w,h=im.size
   y=a(prepare(im,rt))
   assert np.array_equal(y['pred_boxes'][0].cpu().numpy(),bb[200+j]),j
   p.append(y['pred_logits'][0].sigmoid()[:,cats].cpu().numpy())
   if j>=256:
    pred=post(y,torch.tensor([[w,h] if rt else [h,w]],device='cuda'))[0]
    labels.append(pred['labels'].cpu().numpy());values.append(pred['scores'].cpu().numpy());boxes.append(pred['boxes'].cpu().numpy())
 for f in z:f.close()
 val=[int(r['image']) for r in rows[256:]]
 metrics,pr,rec,idx,t=official(gt,np.array(val),np.array(labels),np.array(values),np.array(boxes))
 result=next(float(r['AP']) for r in read('data/modules_'+fam+'_256.csv') if r['arm']=='cls')
 assert abs(metrics[0]*100-result)<1e-9
 print('C',fam,result,round(time.perf_counter()-st,3),flush=True)
 return np.asarray(p,dtype='f8'),val
def analyze(fam):
 p,ids=replay(fam);rows=[];totals=[]
 mini=read('data/mini_all.csv')
 for cid,cat in enumerate(IDS):
  check();d=load(2,fam,cat,'val');ii=[ids.index(i) for i in d['ids'] if i in ids];n=len(ii)
  d['gt']=d['gt'][:n];d['stat']['gt']=sum(map(len,d['gt']))
  d['ovs']=[u[:n] for u in d['ovs']]
  A,B=[u[:n] for u in d['sc']];C=p[np.asarray(ii)+256,:,cid]
  d['sc']=[A,C];d['ref'][1]=p[:256,:,cid]
  v=d['pairs'];w=v[v[:,0]<n].copy();w[:,2]=w[:,1];w[:,4]=w[:,3];d['pairs']=w
  assert d['stat']['gt']>0
  for k in [100,20]:
   ov=d['ovs'][0]
   ya=score(ov,-A,k);yc=score(ov,-C,k);yb=score(d['ovs'][1],-B,k)
   assert score(ov,ranks(C),k)==yc
   top=rank_at(C,d['ref'][1],(0,3,7))
   assert score(ov,top,k)==yc
   meta=dict(fam=fam,cat=cat,n=n,gt=d['stat']['gt'],pairs=len(w),K=k,A=float(ya),B=float(yb),C=float(yc),C_minus_A=float(yc-ya),B_minus_A=float(yb-ya))
   totals.append(meta)
   if not len(w):continue
   for a in ARMS:
    check();dst,src=index_pair(w,A.shape[1],a)
    u=A.copy();u.flat[dst]=C.flat[src];raw=score(ov,-u,k)-ya
    e=Sparse(d,k,a,16,3);v1=[e.run(s)-ya for s in subs()]
    zmin,zmax=np.argmin(v1),np.argmax(v1)
    for z in [0,zmin,zmax]:assert score(ov,mix(d,a,list(subs())[z]),k)-ya==v1[z]
    orig=next(u for u in mini if u['fam']==fam and u['cat']==cat and u['arm']==a and int(u['K'])==k)
    rows.append(dict(**meta,arm=a,Craw=float(raw),Cordinal=float(v1[0]),Cmin=float(min(v1)),Cmax=float(max(v1)),zmin=zmin,zmax=zmax,Cpos=sum(x>0 for x in v1),Bordinal=orig['empty'],Bmin=orig['lo'],Bmax=orig['hi']))
  print('replay',fam,cat,len(w),flush=True)
 write(f'data/bridge_{fam}.csv',rows);write(f'data/bridge_native_{fam}.csv',totals)
if __name__=='__main__':analyze(sys.argv[1])
