"""Exhaustive paired analysis. Read only after all eight large runs have clean, complete receipts."""
from large import *
from decisions import decide,FOCUS,passes,A,R,H,sign
from verify_events import effects
from itertools import permutations
from time import sleep
def verify_shard(item):
 fam,start=item;end=min(start+BLOCK,DOM)
 banks=[];manifest=[]
 for a in ARMS:
  p=Path('ExactReplay/large')/fam/a/f'{start:07d}'
  z=json.loads(p.with_suffix('.json').read_text())
  buf=p.with_suffix('.bin').read_bytes()
  assert len(buf)==z['bytes'] and hashlib.sha256(buf).hexdigest()==z['sha256']
  vals=list(fractions(buf))
  assert (z['start'],z['stop'],len(vals))==(start,end,end-start)
  assert str(min(vals))==z['min_R']==str(vals[z['argmin']-start])
  assert str(max(vals))==z['max_R']==str(vals[z['argmax']-start])
  banks.append(vals)
  manifest.append(dict(family=fam,arm=a,**z))
 stats={}
 def accumulate(name,val,i):
  if name not in stats:stats[name]=[val,val,i,i];return
  v=stats[name]
  if val<v[0]:v[0],v[2]=val,i
  if val>v[1]:v[1],v[3]=val,i
 for i,values in enumerate(zip(*banks,strict=True),start):
  for name,s in zip(ARMS,values):accumulate(name,s,i)
  ss,sx,xs,xx=values
  d=xx-ss;e=sx-xs
  for name,s in zip(('D','E','CZ','CM'),(d,e,(d+e)/2,(d-e)/2)):accumulate(name,s,i)
  for j,t in itertools.combinations(range(4),2):accumulate(ARMS[j]+'-'+ARMS[t],values[j]-values[t],i)
 return manifest,stats
def combine():
 allrows=[];allbounds=[];decisions=[];times=[];selection=[]
 opts=list(independent.choices(32,6));assert len(opts)==DOM
 for fam in FAMS:
  total={};base=Path(f'Certificates/{fam}_val_Car_100_{DOM}')
  for a in ARMS:
   info=read(Path('ExactReplay/large')/fam/a/'summary.csv')[0]
   assert int(info['replayed'])==DOM and int(info['violations'])==0
   times.append(info)
  with get_context('fork').Pool(8) as pool:
   for n,(manifest,stats) in enumerate(pool.imap(verify_shard,[(fam,i) for i in range(0,DOM,BLOCK)])):
    if n%25==0:print(fam,n,flush=True)
    allrows.extend(manifest)
    for key,(lo,hi,il,ih) in stats.items():
     if key not in total:total[key]=[lo,hi,il,ih]
     dst=total[key]
     if lo<dst[0]:dst[0],dst[2]=lo,il
     if hi>dst[1]:dst[1],dst[3]=hi,ih
  y0=F(read(base/'native.csv')[0]['AP_R'])
  results={m:{a:next((F(x['L']),F(x['U'])) for x in read(base/a/'endpoints.csv') if x['method']==m) for a in ARMS} for m in METHOD}
  for m,b in results.items():
   b.update(effects([b[a] for a in ARMS]))
   for a,c in itertools.combinations(ARMS,2):b[a+'-'+c]=(b[a][0]-b[c][1],b[a][1]-b[c][0])
  results['Enumeration']={k:v[:2] for k,v in total.items()}
  for m,b in results.items():
   for key,(l,u) in b.items():
    x,y,i,j=total[key]
    assert l<=x<=y<=u
    allbounds.append(dict(family=fam,method=m,quantity=key,domain=DOM,L=l,U=u,width=float(u-l),minimum=float(x),maximum=float(y),slack=float(u-l-y+x),argmin=i,argmax=j,min_batches='|'.join(map(str,opts[i])),max_batches='|'.join(map(str,opts[j]))))
   for i,a in enumerate(ARMS):
    best=all((b[a+'-'+c][0] if i<j else -b[c+'-'+a][1])>=0 for j,c in enumerate(ARMS) if j!=i)
    selection.append(dict(family=fam,method=m,arm=a,weak_best=int(best),positive_vs_Y0=int(b[a][0]>y0)))
    for t in FOCUS:
     margin=F(t,20);pair=(b[a][0]-y0,b[a][1]-y0);lab=decide(pair,margin)
     truth=decide((total[a][0]-y0,total[a][1]-y0),margin)
     assert lab==H or lab==truth
     decisions.append(dict(family=fam,arm=a,method=m,delta=float(margin),lower=float(pair[0]),upper=float(pair[1]),decision=lab,oracle=truth if truth!=H else 'Reference-dependent'))
 save('ExactReplay/LARGE_SHARDS.csv',allrows);save('ExactReplay/LARGE_PAIRED_BOUNDS.csv',allbounds)
 save('ExactReplay/LARGE_RUNS.csv',times);save('TransferDecisions/LARGE_DECISIONS.csv',decisions);save('TransferDecisions/LARGE_SELECTION.csv',selection)
 print('PASS',sum(r['stop']-r['start'] for r in allrows),'arm choices')
if __name__=='__main__':
 if '--wait' in sys.argv:
  while len(list(Path('ExactReplay/large').glob('*/*/summary.csv')))<8:
   if not active():raise SystemExit('Paused')
   sleep(60)
 try:combine()
 except Exception:
  Path('Runtime/STOP').write_text(traceback.format_exc());raise
