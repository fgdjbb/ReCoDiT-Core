"""EV1 arm comparison. All mathematical bound routines come from the pinned review core."""
from panel import *
from ablation import mechanism as mech, parent
from recodit.compact_replay import CompactReplay
from recodit.certification import Order
from recodit.pooled_pairs import RelevantPooledOrder
from recodit.exact_ap import ap_points,events
from recodit.scoring import hits,TH
from recodit.shared_batches import budget_max
from fractions import Fraction as F
import resource, gzip, traceback, hybrid
METHOD=['GT-prefix','Graph','Exact-local','Hybrid','Fast-G','Full','Intersection','Combined']
def positions(arm,b):
 r,h,s=arm
 ones=np.ones(r.shape[1],bool);a=[];d=[]
 for x,y,t in zip(r,h.transpose(1,2,0),s,strict=True):
  q=Order.build(x,x,x+budget_max(y,b),t)
  low,high=RelevantPooledOrder(q,x,y,b,ones).positions(ones,ones)
  a.append(low);d.append(high)
 return np.stack(a),np.stack(d)
def certify(arm,v,k,b,ts):
 curves={};bounds={}
 def timeit(label,start):ts[label]=clock()-start
 for m,mode in zip(METHOD,['A5','A6-Full']):
  t=clock();tr=[]
  bounds[m],_=parent.stages(arm,v,tuple(range(len(arm[1]))),b,cap=k,trace=tr,mode=mode)
  curves[m]=np.array(tr).transpose(1,0,2);timeit(m+'_s',t)
 (args,curves['Exact-local'],bounds['Exact-local'],ts['parent_s']),acts=hybrid.capture(arm,v,k,b)
 t=clock();curves['Hybrid'],details=hybrid.strengthen(args,curves['Exact-local'],acts);timeit('hybrid_increment_s',t)
 t=clock();curves['Fast-G'],proof,_=mech.fast(args,curves['Exact-local'],True);timeit('fast_increment_s',t)
 t=clock();stats,_,curves['Full']=mech.shared(args,curves['Exact-local']);timeit('full_increment_s',t)
 stats['details']=details;stats['local_gains']=hybrid.summarize_local(stats,details,args[-1])
 t=clock();curves['Intersection']=mech.intersect(curves['Fast-G'],curves['Full']);timeit('intersection_s',t)
 t=clock();curves['Combined']=mech.intersect(curves['Hybrid'],curves['Intersection']);timeit('combined_s',t)
 t=clock();g=sum(x.shape[1] for x in v)
 for m in METHOD:
  pair=mech.ap(curves[m],g)
  if m in bounds:assert bounds[m]==pair
  assert 0<=pair[0]<=pair[1]<=100
  bounds[m]=pair
 timeit('AP_propagation_s',t)
 return args,curves,bounds,stats,proof
import direct,ledger,time
from recodit.exact_ap import validate_events
def checkstop():
 if Path('Runtime/STOP').exists():raise SystemExit('Manual investigation required')
 if Path('Runtime/start.epoch').exists() and time.time()-int(Path('Runtime/start.epoch').read_text())>86000:raise SystemExit('Time limit')
def catalogue(domain):
 if domain in (37,697):
  rows=read(f'ReferenceCatalogues/{domain}.csv')
  opts=[tuple(map(int,r['batches'].split('|'))) if r['batches'] else () for r in rows]
  assert opts==list(independent.choices(*((8,2) if domain==37 else (16,3))))
 else:
  # Prespecified finite safety probes for the supplementary 32-batch certificate.
  assert domain==1149017
  opts=[()]+[(i,) for i in range(32)]+[tuple(sorted((i+j)%32 for j in range(6))) for i in range(32)]
 return opts
def storecurves(path,curves,bounds,g,n):
 arrays={}
 for key,y in curves.items():
  assert y.shape==(2,10,n)
  pair=[]
  for i,side in enumerate(y):
   vs=[]
   for j,row in enumerate(side):
    p,c=events(row,g);validate_events(p,c,g,n)
    arr=np.column_stack([p,c]).astype(np.int32)
    arrays[f'{key}_{i}_{j}']=arr
    vs.append(arr.tolist())
   pair.append(dict(ap=str(bounds[key][i]),events=vs))
  assert tuple(ledger.recalc(pair,g,n))==bounds[key]
 np.savez_compressed(path/'events.npz',**arrays)
 save(path/'endpoints.csv',[dict(method=m,L=l,U=u,lo=float(l),hi=float(u),width=float(u-l)) for m,(l,u) in bounds.items()])
def structure(path,stats,proof,args,images,local,route,rel,tps,opts,complete):
 r,h,o,b,v,c,p,e,l,n=args;m,q=r.shape;k=n//m
 comps=[];wins=[];joint=[]
 mapping={i:j for j,i in enumerate(local)}
 assert not stats['audit']['arm_stop']
 for row,(im,block,stop,orders,paths) in zip(stats['audit']['rows'],stats['tracks'],strict=True):
  ids=np.asarray(block);ix=ids%q
  if im in mapping:
   pos=route[:,mapping[im],:][:,ix]
  else:
   pos=np.argsort(np.argsort(r[im],kind='stable'),kind='stable')[ix][None]+1
  ords=np.argsort(pos,axis=1,kind='stable');cuts=(pos<=k).sum(1)
  states,first=np.unique(np.column_stack([ords,cuts]),axis=0,return_index=True)
  variants=len(set(map(tuple,states[:,:-1])))
  ok=proof[tuple(block)]
  if complete:assert ok==(variants==1)
  else:assert not ok or variants==1
  legal=dict(orders);sig=[];varcount=set();varid=set();kept=set()
  for state,z in zip(states,first):
   perm=state[:-1];cut=int(state[-1]);w=tuple(ids[perm])
   hit=hits(v[im][ix[perm]],None).astype(bool)
   if not stop:assert w in legal and np.array_equal(hit,legal[w])
   seq=perm[:cut];lab=hit[:,:cut]
   kept.add(tuple(ix[seq]))
   bitmap=np.zeros_like(hit);bitmap[:,seq]=lab
   varcount.add(tuple(lab.sum(1)));varid.add(bitmap.tobytes())
   assert np.array_equal(bitmap,tps[z][:,np.searchsorted(rel,ids)]<=n)
   slot=' '.join(map(str,ix[perm]))
   rec=dict(image=images[im],component=row['index'],z=int(z),batches='|'.join(map(str,opts[z])),order=slot,kept=cut,tp_per_iou=' '.join(map(str,lab.sum(1))),tp_slots_by_iou='|'.join(' '.join(map(str,ix[seq][line])) for line in lab))
   sig.append((set(ix[seq]),tuple(ix[perm]),bitmap,rec))
   if len(states)>1:wins.append(rec)
  optional=bool((~c[im,ix]).any())
  related=0
  if optional and variants>1:
   for (a,x,xp,ra),(d,y,yp,rb) in itertools.combinations(sig,2):
    if a==d or x==y or np.array_equal(xp,yp):continue
    # Require a reversed pair linked to a membership change, not just coincident events.
    flip=[(i,j) for i,j in itertools.combinations(x,2) if y.index(i)>y.index(j)]
    affected=set(ix[(xp!=yp).any(0)])
    coupled=[(i,j) for i,j in flip if {i,j}&(a^d) and {i,j}&affected]
    if coupled:
     related=1;joint.append(dict(image=images[im],component=row['index'],z1=ra['z'],z2=rb['z'],changed=' '.join(map(str,sorted(a^d))),tp_changed=' '.join(map(str,sorted(affected))),reversed_pairs=str(coupled)));break
  comps.append(dict(**{key:val for key,val in row.items() if key!='image'},**stats['local_gains'][tuple(sorted(block))],image=images[im],slots=' '.join(map(str,ix)),orders=variants,sequences=len(kept),optional=int(optional),tp_identity=int(len(varid)>1),tp_count=int(len(varcount)>1),joint_effect=related))
 if comps:save(path/'components.csv',comps)
 if wins:save(path/'orders.csv',wins)
 if joint:save(path/'joint.csv',joint)
 uncertain={images[i] for i in np.flatnonzero((p&~c).any(1))}
 multi={z['image'] for z in comps if z['orders']>1}
 return dict(components=len(comps),multiple=sum(t['orders']>1 for t in comps),multi_images=len(multi),co_images=len(multi&uncertain),co_components=sum(t['orders']>1 and t['optional'] for t in comps),coupled=len(joint),tp_identity=sum(t['tp_identity'] for t in comps),tp_count=sum(t['tp_count'] for t in comps),overflow=stats['overflow'],nodes=stats['audit']['nodes'],paths=stats['paths'])
def run_replay(path,arm,ind,v,images,args,curves,bounds,stats,proof,domain,ts):
 start=clock()
 r,h,o,b,_,c,p,e,l,n=args;m,q=r.shape;k=n//m
 opts=catalogue(domain);full=len(opts)==domain
 low=np.maximum.reduce([y[0] for y in curves.values()]);high=np.minimum.reduce([y[1] for y in curves.values()])
 assert (low<=high).all() and (np.diff(low,axis=1)>=0).all() and (np.diff(high,axis=1)>=0).all()
 loc_min,loc_max=positions(arm,b)
 assert np.array_equal(loc_min<=k,p) and np.array_equal(loc_max<=k,c)
 edge=np.stack([(t>=.5).any(1) for t in v])
 rel=np.flatnonzero((edge&p).ravel());unc=p&~c
 t=clock();rep=direct.Replay(ind,v,k);ts['direct_setup_s']=clock()-t
 local=rep.mixed;g=rep.g
 route=np.empty((len(opts),len(local),q),np.uint16)
 tp=np.full((len(opts),10,len(rel)),n+1,dtype=np.int32)
 early=rep.route.copy();late=early.copy()
 records=[];dt=0.;checks=0;memory=resource.getrusage(0).ru_maxrss
 pos=np.arange(1,n+1);e=e.ravel();l=l.ravel()
 for z,opt in enumerate(opts):
  if z%25==0:checkstop()
  t=clock();out=rep.run(opt);sec=clock()-t;dt+=sec
  ap,ids,idx,actions,lines=out
  assert all(x<=ap<=y for x,y in bounds.values()),('AP violation',z)
  direct.check_strict(out,g,n,low,high)
  if z in (0,len(opts)-1):
   direct.compare(rep,opt,out);checks+=1
  assert (e[ids]<=pos).all() and (l[ids]>=pos).all()
  route[z]=rep.route[local]
  early[local]=np.minimum(early[local],route[z]);late[local]=np.maximum(late[local],route[z])
  rid=ids[idx];where=np.searchsorted(rel,rid);assert np.array_equal(rel[where],rid)
  tp[z][:,where]=np.where(actions>0,idx+1,n+1)
  records.append(dict(z=z,batches='|'.join(map(str,opt)),AP_R=ap,AP=float(ap),direct_s=sec,TP50=len(lines[0]),TP75=len(lines[5]),pool_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),tp_sha256=hashlib.sha256(tp[z].tobytes()).hexdigest()))
 if full:assert np.array_equal(early,loc_min) and np.array_equal(late,loc_max)
 else:assert (early>=loc_min).all() and (late<=loc_max).all()
 hybrid.check_batch(stats['details'],rel,tp,n)
 mechanism=structure(path,stats,proof,args,images,local,route,rel,tp,opts,full)
 witness=[]
 for im,slot in zip(*np.nonzero(unc)):
  y=route[:,np.searchsorted(local,im),slot]
  sel=y<=k
  zin=int(np.argmax(sel)) if sel.any() else -1;zout=int(np.argmin(sel)) if not sel.all() else -1
  if full:assert min(zin,zout)>=0
  tpz=np.array([],int)
  if edge[im,slot]:tpz=np.flatnonzero((tp[:,:,np.searchsorted(rel,im*q+slot)]<=n).any(axis=1))
  witness.append(dict(image=images[im],slot=slot,source='B' if o[im,slot] else 'A',edge=int(edge[im,slot]),tp_seen=int(len(tpz)>0),z_tp=int(tpz[0]) if len(tpz) else '',z_in=zin,z_out=zout,position_in=y[zin] if zin>=0 else '',position_out=y[zout] if zout>=0 else '',selected=int(sel.sum())))
 if witness:save(path/'witness.csv',witness)
 np.savez_compressed(path/'audit.npz',images=images,certain=np.packbits(c),possible=np.packbits(p),eligible=np.packbits(edge),shape=r.shape,relevant=rel,first=tp[0],changes=np.diff(tp,axis=0),N=n,G=g)
 save(path/'exact.csv',records)
 ts.update(direct_s=dt,total_checked_replay_s=clock()-start,comparison_choices=checks,pre_replay_rss_kib=memory)
 return dict(**mechanism,C=int(c.sum()),P=int(p.sum()),uncertain=int(unc.sum()),uncertain_images=int(unc.any(1).sum()),uncertain_edge=int((edge&unc).sum()),uncertain_tp=sum(x['tp_seen'] for x in witness),choices=len(opts),complete=full,N=n,G=g,prefix_checks=10*n*len(opts),global_checks=n*len(opts),local_extrema_checks=2*r.size if full else 0,violations=0)
def native(d,ab,k,path):
 rows=[]
 for code,bank,(r,h,u,v),ov in zip(FAMS[d['fam']],d['banks'],ab,d['ovs']):
  start=clock();g=sum(z.shape[1] for z in ov)
  a=(u,v,np.zeros(r.shape,bool));dr=independent.Direct(ov,k)
  ap,ids,tp,actions=dr.run(a,())
  assert ap==ap_points([direct.canonical(np.flatnonzero(line)+1,g,len(ids)) for line in tp])
  # Monotonic shifts of each batch in the unique protected rank order were checked in panel.ranks.
  assert (np.diff(r.ravel()[ids])>0).all()
  rows.append(dict(source=code,AP_R=ap,AP=float(ap),TP50=tp[0].sum(),TP75=tp[5].sum(),GT=g,order_invariance='all-batch monotonicity',seconds=clock()-start))
 save(path/'native.csv',rows)
def evaluate(d,k,domain,ab,arm,base,rank_s):
 path=base/arm;path.mkdir(exist_ok=True)
 if (path/'complete.json').exists():return
 checkstop()
 j,b={37:(8,2),697:(16,3),1149017:(32,6)}[domain]
 ts=dict(rank_s=rank_s,prep_s=d['prep_s'],pairing_s=d['pairing_s'])
 t=clock();a,ind=exchange(ab,d['mapping'],arm,j)
 assert a[2].sum()==d['summary']['pairs']
 ts['arm_setup_s']=clock()-t
 v=d['ovs'][0]
 print('start',path,time.ctime(),flush=True)
 args,curves,bounds,stats,proof=certify(a,v,k,b,ts)
 g=sum(x.shape[1] for x in v);n=len(v)*k
 print('certified',path,round(clock()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
 storecurves(path,curves,bounds,g,n)
 summary=run_replay(path,a,ind,v,d['ids'],args,curves,bounds,stats,proof,domain,ts)
 ts.update(total_arm_s=clock()-t,peak_rss_kib=resource.getrusage(0).ru_maxrss)
 save(path/'time.csv',[ts])
 save(path/'summary.csv',[summary])
 meta={p.name:sha(p) for p in path.iterdir() if p.is_file() and p.name!='complete.json'}
 (path/'complete.json').write_text(json.dumps(meta))
 print('done',path,summary,ts,flush=True)
def run(fam,cat,k,domain,panel='val'):
 checkstop()
 assert Path('Pilot/replay_parity.csv').exists()
 d=prepare(fam,cat,panel)
 base=Path('Certificates')/f'{fam}_{panel}_{cat.replace(" ","-")}_{k}_{domain}'
 base.mkdir(exist_ok=True,parents=True)
 if not d['summary']['pairs']:
  (base/'unavailable').write_text('zero matched pairs');return
 t=clock();ab=ranks(d,domain==1149017);rank_s=clock()-t
 native(d,ab,k,base)
 for arm in ARMS:evaluate(d,k,domain,ab,arm,base,rank_s)
if __name__=='__main__':
 try:run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),*sys.argv[5:])
 except Exception:
  Path('Runtime/STOP').write_text(str(sys.argv)+'\n'+traceback.format_exc());raise
