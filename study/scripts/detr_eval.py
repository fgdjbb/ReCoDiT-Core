from modules import *
from decide import *
from tailbound import hits
import zipfile
DST=Path('data/detr')
tasks=['R50','R101','cls','box','query','decoder']
def coco(gt,res,ids):
 t=time.perf_counter();ev=COCOeval(gt,gt.loadRes(res),'bbox');ev.params.imgIds=ids
 ev.evaluate();ev.accumulate();ev.summarize()
 return ev.stats,ev.eval['precision'],ev.params.catIds,time.perf_counter()-t
def sliced(files,keep,cat,part,cut=None):
 tag='dev' if part=='dev' else 'val'
 ids=[];ix=[];gt=[];ann=[];sizes=[]
 label=defaultdict(list)
 for r in json.loads((EV2/'Assets'/f'{tag}_ordinary_input.json').read_text()):
  if r['category_id']==IDS[cat]:label[r['image_id']].append(r)
 for j,r in enumerate(files):
  if r['split']!=part:continue
  w,h=[int(r[t]) for t in ['width','height']];num=int(r['image'])
  gg=[];aa=[]
  for t in sorted(label[num],key=lambda a:a['id']):
   x,y,ww,hh=t['bbox']
   if t.get('iscrowd') or t.get('ignore') or min(ww,hh,t['area'])<=0 or min(x,y)<0 or x+ww>w+1e-6 or y+hh>h+1e-6 or not np.isfinite([x,y,ww,hh,t['area']]).all():break
   gg.append([x,y,x+ww,y+hh]);aa.append(t['id'])
  else:
   ids.append(num);ix.append(j);gt.append(np.array(gg,'f8').reshape(-1,4));ann.append(aa);sizes.append([w,h,w,h])
 ci=list(IDS).index(cat)
 refs=[keep[q]['sc'][200:456,:,ci].astype(float) for q in tasks[:2]]
 raw=[keep[q]['xy'][ix].astype(float)*np.array(sizes)[:,None] for q in tasks[:2]]
 scores=[keep[q]['sc'][ix,:,ci].astype(float) for q in tasks[:2]]
 ov=[[geom(bb,g) for bb,g in zip(bb0,gt)] for bb0 in raw]
 st,v=pairs_for(ov,scores,gt,ids,ann,cut)
 return dict(gt=gt,ids=ids,ann=ann,stat=st,pairs=v,sc=scores,ref=refs,ovs=ov,bb=raw)
class General:
 def __init__(self,d,k,a):
  self.r,_,dst,src=rmapping(d,a,16);self.q=d['sc'][0].shape[1];self.k=k
  self.off=increments(d['sc'][0].ravel(),d['ref'][0],16)
  self.off[:,dst]=increments(d['sc'][1].ravel()[src],d['ref'][1],16)
  self.ov=d['ovs'][0];self.g=d['stat']['gt'];self.grid=np.arange(len(self.r))[:,None]*self.q
  self.ok=np.zeros_like(self.r,bool)
  for i,w in enumerate(self.ov):
   if w.shape[1]:self.ok[i]=w.max(1)>=.5
  self.memo={};self.labs=np.zeros((10,self.r.size),bool);self.pos=np.empty(self.r.size,'i4');self.last=None
 def run(self,s):
  r=self.r.ravel().copy()
  for x in s:r+=self.off[x]
  rows=np.argsort(r.reshape(-1,self.q),axis=1,kind='stable')[:,:self.k]+self.grid
  for i in range(len(rows)) if self.last is None else np.flatnonzero(np.any(rows!=self.last,axis=1)):
   items=rows[i][self.ok.ravel()[rows[i]]]
   if len(items):
    key=tuple(items)
    if key not in self.memo:self.memo[key]=hits(self.ov[i],items%self.q)
    self.labs[:,items]=self.memo[key]
  self.last=rows
  flat=rows.ravel();seq=flat[np.argsort(r[flat],kind='stable')];self.pos[seq]=np.arange(1,len(flat)+1)
  live=flat[self.ok.ravel()[flat]]
  return sum(perlevel(np.sort(self.pos[live][z]).tobytes(),self.g) for z in self.labs[:,live])*F(10,101)
def compare(files,keep):
 from cost import mech,hybrid,payload
 from recodit.contract import raw,ordinary
 from closure import refine
 src=[];arms=[];grid=[];selection=[];cont=[];bounds=[];S=list(subs())
 for cat in IDS:
  check();start=time.perf_counter();dev=sliced(files,keep,cat,'dev')
  if dev['stat']['eligible']==0:
   src.append(dict(cat=cat,reason='no_dev'));continue
  d=sliced(files,keep,cat,'val',dev['stat']['cut']);g=d['stat']['gt'];prep=time.perf_counter()-start
  banks=[np.concatenate([q,w[:,:,None]],axis=2) for q,w in zip(d['bb'],d['sc'])]
  ref=[list(np.split(x,16)) for x in d['ref']]
  desc=dict(cat=cat,devGT=dev['stat']['gt'],devlinked=dev['stat']['eligible'],**d['stat'],prep_s=prep,support_sha=hashlib.sha256(d['pairs'].tobytes()).hexdigest())
  src.append(desc)
  if not g or not len(d['pairs']):
   desc['reason']='no_GT' if not g else 'no_pairs'
   write(DST/'panels.csv',src);continue
  desc['reason']='included'
  for k in (100,20):
   raw(banks,d['gt'],ref,k,3,ordinary(banks[0],d['gt']))
   A,B=d['sc'];ov=d['ovs'][0];Y0=score(ov,-A,k);YB=score(d['ovs'][1],-B,k);vec=[]
   for ar in ARMS:
    check();meta=dict(cat=cat,K=k,arm=ar,pairs=len(d['pairs']))
    dst,fo=index_pair(d['pairs'],A.shape[1],ar)
    t=time.perf_counter();eng=General(d,k,ar);t1=time.perf_counter();vs=[eng.run(s) for s in S];t2=time.perf_counter()
    low=min(vs);high=max(vs);p=vs.index(low);q=vs.index(high)
    vec.append(vs)
    for j in {0,p,q,167}:
     assert score(ov,mix(d,ar,S[j]),k)==vs[j]
    def direct(at,mult=1):
     z=A.copy();z.flat[dst]=B.flat[at]*mult
     return float(score(ov,-z,k)-Y0)
    row=dict(**meta,Y0=float(Y0),YB=float(YB),raw=direct(fo),slot_diag=direct(dst),wrong_address=(fo!=dst).sum(),raw_half=direct(fo,.5),empty=float(vs[0]-Y0),lo=float(low-Y0),hi=float(high-Y0),zmin=p,zmax=q,Smin=optstr(S[p]),Smax=optstr(S[q]),setup_s=t1-t,replay_s=t2-t1,digest=hashlib.sha256('|'.join(map(str,vs)).encode()).hexdigest())
    arms.append(row);point=time.perf_counter()
    bank=payload(d,ar,16);(args,base,ep,_),act=hybrid.capture(bank,ov,k,3);parenttime=time.perf_counter()-point
    fs={'Exact-local':lambda:base,'Hybrid':lambda:hybrid.strengthen(args,base,act)[0],'Full':lambda:mech.shared(args,base)[2],'Fast-G':lambda:mech.fast(args,base,True)[0]}
    methods={}
    for m,func in fs.items():
     t=time.perf_counter();curve=func();l,u=mech.ap(curve,g);dt=time.perf_counter()-t
     if m=='Exact-local':assert (l,u)==ep
     (a,b),count=refine(curve,g)
     if not l<=a<=low<=high<=b<=u:
      Path('logs/quarantine_detr.txt').write_text(str((meta,m,p,q,a,b,low,high)));raise ArithmeticError(meta)
     bounds.append(dict(**meta,m=m,build_parent_s=parenttime,extra_s=dt,lo=float(l-Y0),hi=float(u-Y0),lower=float(a-Y0),upper=float(b-Y0),nchanged=count))
     methods[m]=(l-Y0,u-Y0);methods[m+'+1']=(a-Y0,b-Y0)
    for j in range(41):
     cut=F(j,20);ab=[passes(v-Y0,cut) for v in vs];opp=next((i for i,x in enumerate(ab) if x!=ab[0]),None)
     gr=dict(**meta,m=float(cut),primary=int(j in focus),point='A' if ab[0] else 'R',truth=label(low-Y0,high-Y0,cut),num_pass=sum(ab),z=opp,S=optstr(S[opp]) if opp is not None else '',opposite=float(vs[opp]-Y0) if opp is not None else '',sample20=label(min(vs[i] for i in seq20(S))-Y0,max(vs[i] for i in seq20(S))-Y0,cut))
     for m,(l,u) in methods.items():gr[m]=label(l,u,cut)
     if opp is not None:
      assert gr['truth']=='U'
      gr['truth']='M'
      assert score(ov,mix(d,ar,S[opp]),k)==vs[opp]
     grid.append(gr)
    print('done',cat,k,ar,row['empty'],row['lo'],row['hi'],flush=True)
   for name,vs in zip(['D','E','CZ','CM'],zip(*[quant(u) for u in zip(*vec)])):
    cont.append(dict(cat=cat,K=k,target=name,empty=float(vs[0]),lo=float(min(vs)),hi=float(max(vs)),zmin=vs.index(min(vs)),zmax=vs.index(max(vs))))
   for include in [0,1]:
    choices=([ [Y0]*len(S) ] if include else [])+vec;nameset=(['Y0'] if include else [])+ARMS
    init=[x[0] for x in choices];pick=init.index(max(init));reg=[max(x)-x[pick] for x in zip(*choices)];z=reg.index(max(reg))
    selection.append(dict(cat=cat,K=k,y0=include,pick=nameset[pick],loss=sum(x>0 for x in reg),regret=float(max(reg)),median=float(statistics.median(reg)),z=z,S=optstr(S[z])))
   for nm,rs in zip(['panels','arms','bounds','grid','contrasts','selections'],[src,arms,bounds,grid,cont,selection]):write(DST/(nm+'.csv'),rs)
 write(DST/'panels.csv',src)
