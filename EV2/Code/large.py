"""Optional large exact replay, with the same independent sorter, matcher and R check as the main run."""
from experiment import *
from multiprocessing import get_context
import struct,shutil,gc
DOM=1149017
BLOCK=2048
LIMIT=83200
def fraction_bytes(x):
 a,b=(v.to_bytes((v.bit_length()+7)//8 or 1,'big') for v in x.as_integer_ratio())
 return struct.pack('>HH',len(a),len(b))+a+b
def fractions(buf):
 i=0
 while i<len(buf):
  a,b=struct.unpack_from('>HH',buf,i);i+=4
  assert min(a,b)>0 and i+a+b<=len(buf)
  yield F(int.from_bytes(buf[i:i+a],'big'),int.from_bytes(buf[i+a:i+a+b],'big'))
  i+=a+b
 assert i==len(buf)
def active():
 return (not Path('Runtime/STOP').exists() and not Path('Runtime/pause_large').exists() and
  time.time()-int(Path('Runtime/start.epoch').read_text())<LIMIT and shutil.disk_usage('.').free>3.5*2**30)
def config(fam,arm):
 global base,opts,rep,low,high,e,l,positions_all,p,ctotal,required,probes,lower,upper,dir0,g,unc,locmin,locmax
 base=Path('Certificates')/f'{fam}_val_Car_100_{DOM}'/arm
 checkstop()
 for name,dig in json.loads((base/'complete.json').read_text()).items():assert sha(base/name)==dig
 dir0=Path('ExactReplay/large')/fam/arm;dir0.mkdir(exist_ok=True,parents=True)
 opts=list(independent.choices(32,6));assert len(opts)==DOM
 d=prepare(fam,'Car')
 ab=ranks(d,True)
 a,ind=exchange(ab,d['mapping'],arm,32);del ab
 v=d['ovs'][0];r,h,o=ind;m,q=r.shape;n=m*100;g=d['summary']['gt']
 contract.arm_check(ind,v,tuple(range(32)),6,(),100)
 with np.load(base/'audit.npz') as z:
  assert z['G']==g and z['N']==n and z['images'].tolist()==d['ids']
  c,p,edge=[np.unpackbits(z[k],count=m*q).astype(bool) for k in ['certain','possible','eligible']]
 assert (c<=p).all()
 unc=np.flatnonzero(c!=p);ctotal=int(c.sum())
 locmin,locmax=positions(a,6)
 assert np.array_equal((locmin<=100).ravel(),p) and np.array_equal((locmax<=100).ravel(),c)
 ceiling=r+budget_max(np.moveaxis(h,0,-1),6)
 order=Order.build(r,r,ceiling,o)
 e,l=RelevantPooledOrder(order,r.ravel(),h.reshape(32,-1).T,6,edge).positions(c,p)
 positions_all=np.arange(1,n+1)
 lower=F(0);upper=F(100)
 low=np.zeros((10,n),np.int32);high=np.full((10,n),g,np.int32)
 with np.load(base/'events.npz') as ev:
  rows=read(base/'endpoints.csv');assert len(rows)==8
  for row in rows:
   mth=row['method'];pair=[]
   lower=max(lower,F(row['L']));upper=min(upper,F(row['U']))
   for i,side in enumerate([low,high]):
    vals=[]
    for j in range(10):
     events0=ev[f'{mth}_{i}_{j}'];vals.append(events0.tolist())
     x,y=events0.T
     curve=np.repeat(y,np.diff(np.r_[x,n+1]))
     side[j]=(np.maximum if not i else np.minimum)(curve,side[j])
    pair.append(dict(ap=row['U' if i else 'L'],events=vals))
   ledger.recalc(pair,g,n)
 assert (low<=high).all() and all((np.diff(s,axis=1)>=0).all() for s in (low,high))
 probes={tuple(map(int,r['batches'].split('|'))) if r['batches'] else ():(F(r['AP_R']),r['pool_sha256']) for r in read(base/'exact.csv')}
 assert len(probes)==65
 rep=direct.Replay(ind,v,100)
 # For pure-origin rows every comparison is fixed. Only mixed rows can change their routing.
 mix=rep.mixed
 for i in [locmin,locmax]:
  fixed=np.ones(len(r),bool);fixed[mix]=False
  assert np.array_equal(i[fixed],rep.route[fixed])
 locmin=locmin[mix].astype('uint16');locmax=locmax[mix].astype('uint16')
 assert np.array_equal(edge,rep.base.relevant)
 required=n-ctotal
def work(start):
 try:
  if not active():return False
  t0=clock();cpu=time.process_time();end=min(start+BLOCK,DOM)
  folder=dir0/f'{start:07d}';f=folder.with_suffix('.bin');meta=folder.with_suffix('.json')
  if meta.exists():
   info=json.loads(meta.read_text());assert info['sha256']==sha(f) and info['start']==start and info['stop']==end;return True
  elapsed=0;traces=hashlib.sha256();buf=bytearray();vmin=vmax=None;checked=0
  zhits=np.zeros(len(unc),np.int64)
  for z in range(start,end):
   if z%128==0 and not active():return False
   s=opts[z];tic=clock();out=rep.run(s);elapsed+=clock()-tic
   ap,ids,idx,actions,tp=out
   assert lower<=ap<=upper,(start,z,'AP')
   direct.check_strict(out,g,rep.n,low,high)
   assert (e[ids]<=positions_all).all() and (l[ids]>=positions_all).all()
   route=rep.route[rep.mixed]
   assert (route>=locmin).all() and (route<=locmax).all()
   if len(unc):
    members=rep.route.ravel()[unc]<=100
    assert int(members.sum())==required
    zhits+=members
   if s in probes:
    assert probes[s]==(ap,hashlib.sha256(ids.tobytes()).hexdigest())
    checked+=1
   if z==0 or z==DOM-1:direct.compare(rep,s,out)
   for line in tp:
    traces.update(struct.pack('>I',len(line)));traces.update(line)
   buf.extend(fraction_bytes(ap))
   if vmin is None or ap<vmin:vmin=ap;imin=z
   if vmax is None or ap>vmax:vmax=ap;imax=z
  t=folder.with_suffix('.partial');t.write_bytes(buf);t.replace(f)
  info=dict(start=start,stop=end,sha256=sha(f),events=traces.hexdigest(),bytes=len(buf),min_R=str(vmin),argmin=imin,max_R=str(vmax),argmax=imax,probes=checked,uncertain_selected=zhits.tolist(),direct_s=elapsed,cpu_s=time.process_time()-cpu,wall_s=clock()-t0,rss_kib=resource.getrusage(0).ru_maxrss,finish=time.time())
  t=folder.with_suffix('.pending');t.write_text(json.dumps(info));t.replace(meta)
  return True
 except Exception:
  Path('Runtime/STOP').write_text(str(dir0)+' '+str(start)+'\n'+traceback.format_exc());raise
def execute(fam,arm,workers):
 start=time.time();config(fam,arm);gc.collect()
 print(fam,arm,'ready',time.ctime(),workers,flush=True)
 if not active():return
 ready=time.time()
 # The first block is timed on one worker. The rest is a throughput experiment.
 if not work(0):return
 t=time.time()
 print('first block',t-ready,flush=True)
 with get_context('fork').Pool(workers) as pool:
  for i,ok in enumerate(pool.imap_unordered(work,range(BLOCK,DOM,BLOCK)),2):
   if not ok:return
   if i%20==0:print(fam,arm,i,round(time.time()-t,1),flush=True)
 records=[json.loads(p.read_text()) for p in sorted(dir0.glob('*.json')) if p.name[0].isdigit()]
 assert [v['start'] for v in records]==list(range(0,DOM,BLOCK)) and sum(v['probes'] for v in records)==65
 if len(unc):
  arr=np.sum([v['uncertain_selected'] for v in records],axis=0)
  assert (arr>0).all() and (arr<DOM).all()
 summary=dict(family=fam,arm=arm,domain=DOM,prep_s=ready-start,first_block_s=t-ready,wall_s=time.time()-ready,workers=workers,direct_worker_sum_s=sum(x['direct_s'] for x in records),cpu_sum_s=sum(x['cpu_s'] for x in records),rss_peak_worker_kib=max(x['rss_kib'] for x in records),prefix_checks=rep.n*10*DOM,replayed=DOM,blocks=len(records),violations=0,begin=start,end=time.time())
 save(dir0/'summary.csv',[summary])
 print('complete',summary,flush=True)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2],int(sys.argv[3]))
