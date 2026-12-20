"""Actual same-forward rerun, disjoint contiguous validation panel, alternate exact path."""
import qr_eval as qr
from detr_eval import *
from official_bridge import plug,reference,api
from floating import fvalue
import contextlib
def compare_alt(files,keep,root,target):
 check();v=read(target/'arms.csv')
 ctrl=read(target/'native.csv');new=read(root/'native.csv')
 assert [x['sha256'] for x in ctrl]==[x['sha256'] for x in new] and [x['AP'] for x in ctrl]==[x['AP'] for x in new]
 out=[];other=[];S=list(subs())
 for cat in IDS:
  part=[u for u in v if u['cat']==cat]
  if not part:continue
  cut=sliced(files,keep,cat,'dev')['stat']['cut']
  d=sliced(files,keep,cat,'val',cut);d['boxes']=d['bb']
  assert np.array_equal(d['boxes'][0],d['boxes'][1]) and d['stat']['same_address']==d['stat']['eligible']
  for u in part:
   check();ar=u['arm'];k=int(u['K'])
   start=time.perf_counter();engine=Simple(d,k,ar,16)
   values=[engine.run(s) for s in S];t1=time.perf_counter()
   raw=hashlib.sha256('|'.join(map(str,values)).encode()).hexdigest()
   if u['digest']!=raw:
    Path('logs/quarantine_qr_diff.log').write_text(str((cat,k,ar,u['digest'],raw)));raise ArithmeticError(cat)
   out.append(dict(cat=cat,k=k,arm=ar,checked=len(S),sha256=raw,match=True,sec=t1-start))
   print('independent',target,cat,k,ar,round(t1-start,2),flush=True)
   if cat=='Car' and k==100 and ar=='SS':
    g=reference(d);base=score(d['ovs'][0],-d['sc'][0],k)
    for z,s in enumerate(S):
     check();r=plug(d,ar,s);st=time.perf_counter()
     with contextlib.redirect_stdout(io.StringIO()):y,sw,pp=api(d,g,r,k)
     err=abs(sw-fvalue(pp,d['stat']['gt']))
     if y!=values[z] or err>=1e-9:
      Path('logs/quarantine_qr_api.log').write_text(str((cat,k,z,s,y,values[z],sw,err)));raise ArithmeticError(cat)
     local=np.argsort(r,axis=1,kind='stable')[:,:100]
     if z==0:first=local;initial=pp
     other.append(dict(z=z,S=optstr(s),car_gain=float(y-base),R=float(y),official=sw,err=err,changed_local_images=int((local!=first).any(1).sum()),changed_set_images=int((np.sort(local,axis=1)!=np.sort(first,axis=1)).any(1).sum()),changed_tp_position_lists=sum(not np.array_equal(x,a) for x,a in zip(pp,initial)),TP50=len(pp[0]),TP75=len(pp[5]),sec=time.perf_counter()-st))
     if z%100==0:print('COCOeval',target,z,flush=True)
    write(root/'same_box.csv',other)
  write(root/'independent.csv',out)
 assert len(out)==len(v)
if __name__=='__main__':
 offset=int(sys.argv[1]);assert offset in (0,256)
 root=Path('data/qr_repeat' if offset==0 else 'data/qr_next');root.mkdir(exist_ok=True)
 qr.outdir=root;qr.de.DST=root
 files,keep=qr.forward(offset=offset)
 if offset:
  ref=read(EV2/'EV2_FROZEN_SPLITS.csv')
  assert {v['image'] for v in files[456:]}.isdisjoint({v['image'] for v in ref[456:712]})
  qr.de.compare(files,keep)
 compare_alt(files,keep,root,root if offset else Path('data/qr'))
