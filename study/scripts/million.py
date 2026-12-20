"""Regenerate R and compare exact integers for each common subset, with shard checkpoints."""
from cache import *
import struct,json,sys,os
from itertools import islice
from datetime import datetime,timezone
B=EV2/'ExactReplay';TOTAL=sum(math.comb(32,j) for j in range(7))
def decode(s):
 p=0
 while p<len(s):
  a,b=struct.unpack_from('>HH',s,p);p+=4
  assert a*b>0 and p+a+b<=len(s)
  n=int.from_bytes(s[p:p+a]);d=int.from_bytes(s[p+a:p+a+b]);p+=a+b
  assert d>0
  yield (n,d)
 assert p==len(s)
def shards(f,arm):
 rows=sorted([t for t in read(B/'LARGE_SHARDS.csv') if t['family']==f and t['arm']==arm],key=lambda t:int(t['start']))
 last=0
 for t in rows:
  assert int(t['start'])==last;last=int(t['stop'])
  assert last>int(t['start'])
 assert last==TOTAL==1149017 and len(rows)==562
 return rows
def readshard(f,arm,t):
 path=B/'large'/f/arm/('%07d'%int(t['start']))
 raw=path.with_suffix('.bin').read_bytes()
 info=json.loads(path.with_suffix('.json').read_text())
 assert hashlib.sha256(raw).hexdigest()==info['sha256']==t['sha256'] and len(raw)==int(t['bytes'])
 for key in ('start','stop','min_R','max_R','argmin','argmax','events'):
  assert str(info[key])==t[key]
 out=list(decode(raw));assert len(out)==int(t['stop'])-int(t['start'])
 return out
def eq(a,nd):
 return a.numerator*nd[1]==a.denominator*nd[0]
def critical(f):
 rng=np.random.default_rng(20261219);sample=set();first=0
 for j in range(7):
  m=math.comb(32,j);sample.update(map(int,first+rng.choice(m,min(m,64),replace=False)));first+=m
 key=set()
 for u in read(B/'LARGE_PAIRED_BOUNDS.csv'):
  if u['family']==f:key.update([int(u['argmin']),int(u['argmax'])])
 return sample,key
def run(f,arm,test=False):
 check();start=time.perf_counter();d=load(2,f,'Car','val')
 eng=Simple(d,100,arm,32)
 y0=truth(d,100)[0];assert score(d['ovs'][0],-d['sc'][0],100)==y0
 loc=hist(2,f,'val','Car',100,TOTAL)/arm
 ep=read(loc/'endpoints.csv');L=max(F(u['L']) for u in ep);U=min(F(u['U']) for u in ep)
 a,b=critical(f);s0=time.perf_counter()
 print(datetime.now(timezone.utc),'begin',f,arm,round(s0-start,2),len(a),len(b),flush=True)
 rows=shards(f,arm);it=subs(32,6)
 fn=Path(f'data/fullscan_{f}_{arm}'+('_probe' if test else '')+'.csv')
 complete=read(fn) if fn.exists() else []
 field=['start','stop','tested','cpu_s','wall_s','prep_s','rss_kib','min_z','max_z','min_delta','max_delta','random','key','binary_sha256','time_utc']
 with open(fn,'a') as output:
  w=csv.writer(output)
  if fn.stat().st_size==0:w.writerow(field)
  for i,t in enumerate(rows):
   check();begin=int(t['start']);end=int(t['stop']);opts=list(islice(it,end-begin))
   if i<len(complete):
    u=complete[i];assert int(u['start'])==begin and int(u['stop'])==end and u['binary_sha256']==t['sha256'];continue
   sel=set(range(begin,end));rand=sel&a;keys=sel&b;todo=sorted(rand|keys if test else sel)
   st=time.perf_counter();cpu=time.process_time();vs={}
   if todo:
    nd=readshard(f,arm,t)
    for z in todo:
     if z%256==0:check()
     j=z-begin;x=eng.run(opts[j])
     if not eq(x,nd[j]) or x<L or x>U:
      note=dict(f=f,arm=arm,z=z,S=opts[j],sha256=t['sha256'],new=str(x),historical=str(F(*nd[j])),lower=str(L),upper=str(U))
      Path(f'logs/quarantine_{f}_{arm}_{z}.json').write_text(json.dumps(note))
      raise ArithmeticError((f,arm,z))
     vs[z]=x
    lo=min(vs,key=vs.get);hi=max(vs,key=vs.get)
    if not test:
     assert F(t['min_R'])==vs[lo] and F(t['max_R'])==vs[hi]
     assert vs[int(t['argmin'])]==vs[lo] and vs[int(t['argmax'])]==vs[hi]
   c=time.process_time()-cpu;dt=time.perf_counter()-st
   w.writerow([begin,end,len(todo),c,dt,s0-start,resource.getrusage(0).ru_maxrss,*([lo,hi,float(vs[lo]-y0),float(vs[hi]-y0)] if todo else ['']*4),len(rand),len(keys),t['sha256'],datetime.now(timezone.utc).isoformat(timespec='seconds')])
   output.flush()
   if not test and i%10==0:print(f,arm,end,round(dt,2),round(time.perf_counter()-s0,1),flush=True)
 print(f,arm,'ok',round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='probe':
  for f in ['RT','DINO']:
   for arm in ARMS:run(f,arm,True)
 else:
  for code in sys.argv[1:]:run(*code.split('/'))
