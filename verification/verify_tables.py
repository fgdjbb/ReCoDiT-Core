"""Check saved rational results without model inference. Run from this directory with Python 3.12."""
import csv,hashlib,itertools,statistics,sys
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction as Q
if not __debug__: raise RuntimeError("Please keep assertions enabled.")
data=Path(__file__).resolve().parents[1]/'results'/'EV2'
def read(name):
 with (data/({"LARGE_PAIRED_BOUNDS.csv":"ExactReplay/LARGE_PAIRED_BOUNDS.csv","EV2_HISTORICAL_HYBRID_RESULTS.csv":"../fitted/EV2_HISTORICAL_HYBRID_RESULTS.csv"}.get(name,name))).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def cell(x):return (x['family'],x['panel'],x['category'],x['K'],x['domain'])
def name(c):return '_'.join(c).replace(' ','-')
def dec(l,u,t):
 assert l<=u
 if t==0:return 'Accept' if l>0 else 'Reject' if u<=0 else 'Abstain'
 return 'Accept' if l>=t else 'Reject' if u<t else 'Abstain'
def span(q):return min(q),max(q)
def exact(row,keys=('L_R','U_R')):return tuple(Q(row[k]) for k in keys)
arms=['SS','SX','XS','XX']
certs=['GT-prefix','Graph','Exact-local','Hybrid','Fast-G','Full','Intersection','Combined']
points=['Fixed','Sample-5','Sample-10','Sample-20']
methods=points+certs+['Oracle-arm','Enumeration']
natives={r['cell']:Q(r['AP_R']) for r in read('native_R.csv') if r['source'] in ('0011','R18')}
bounds={(cell(r),r['quantity'],r['method']):exact(r) for r in read('EV2_CERTIFICATE_RESULTS.csv')}
vals=defaultdict(list)
focus={(cell(r),r['arm'],r['method'],Q(r['delta'])):r for r in read('EV2_TRANSFER_DECISION_RESULTS.csv')}
cats={};sample={}
for J,b,d in [(8,2,'37'),(16,3,'697')]:
 cats[d]=['|'.join(map(str,x)) for s in range(b+1) for x in itertools.combinations(range(J),s)]
 assert len(cats[d])==int(d)
 sample[d]=[0]+sorted(range(1,int(d)),key=lambda i:hashlib.sha256(('EV2/sample/'+cats[d][i]).encode()).digest())
for row in read('EV2_EXACT_REPLAY_LEDGER.csv'):
 c=cell(row);d=c[-1]
 if d not in cats:continue
 v=vals[c,row['arm']];assert len(v)==int(row['z']) and row['batches']==cats[d][len(v)]
 v.append(Q(row['AP_R']))
counts=defaultdict(Counter);missed=defaultdict(Counter);grid=[];deltas=[];wd=defaultdict(list);comp=defaultdict(Counter)
for c in sorted(set(c for c,a in vals)):
 f,p,k,K,d=c;y0=natives[name(c)]
 D=[x-s for x,s in zip(vals[c,'XX'],vals[c,'SS'],strict=True)]
 assert span(D)==bounds[c,'D','Enumeration']
 for m in certs+['Enumeration']:
  l,u=bounds[c,'D',m];assert l<=min(D)<=max(D)<=u
  if d=='697' and p=='val':wd[m].append(u-l)
 for a in arms:
  v=vals[c,a]; assert len(v)==int(d)
  b={m:span([v[i] for i in sample[d][:n]]) for m,n in zip(points,[1,5,10,20])}
  b.update({m:bounds[c,a,m] for m in methods[4:]})
  lo,hi=span(v);assert (lo,hi)==b['Enumeration']==b['Oracle-arm']
  for m in certs:
   l,u=b[m];assert l<=lo<=hi<=u
   if d=='697' and p=='val':
    w=u-l-(b['Hybrid'][1]-b['Hybrid'][0]);comp[m][(w>0)-(w<0)]+=1
  b={m:(l-y0,u-y0) for m,(l,u) in b.items()}
  if p!='val':continue
  for t in range(41):
   target=Q(t,20);main=t in (0,5,10,20)
   calls={m:dec(*b[m],target) for m in methods}
   truth=calls['Enumeration']
   for m,y in calls.items():
    bad=y!='Abstain' and y!=truth
    if m not in points:assert not bad
    if main:
     rec=focus[c,a,m,target];assert rec['decision']==y and int(rec['unsupported'])==bad
    for subset in ['all','focus' if main else 'other']:
     counts[d,subset,m][y]+=1
     if bad:missed[d,subset,m][y]+=1
   if d=='697':
    label='reference-dependent' if truth=='Abstain' else 'bound too wide' if calls['Hybrid']=='Abstain' else 'resolved'
    grid.append(dict(family=f,category=k,K=K,arm=a,target_AP=f'{float(target):.2f}',primary=int(main),**calls,Hybrid_status=label))
    if main and calls['Exact-local']=='Abstain' or truth=='Abstain':
     print(f,k,K,a,float(target),label,calls['Fixed'],calls['Sample-20'],[tuple(round(float(x),7) for x in b[m]) for m in ['Exact-local','Hybrid','Enumeration']])
    if truth=='Abstain':
     z=v.index(lo if calls['Fixed']=='Accept' else hi)
     deltas.append(dict(family=f,category=k,K=K,arm=a,target_AP=str(target),empty=str(v[0]-y0),minimum=str(lo-y0),maximum=str(hi-y0),counterexample=z,batches=cats[d][z],point=calls['Fixed'],sample20=calls['Sample-20']))
assert len(grid)==6560 and len(deltas)==6
for r in read('grid_summary.csv'):
 m,s=r['method'],r['subset']
 assert [int(r[x]) for x in ('accept','reject','abstain')]==[counts['697',s,m][y] for y in ('Accept','Reject','Abstain')]
 assert [int(r[x]) for x in ('wrong_accept','wrong_reject')]==[missed['697',s,m][y] for y in ('Accept','Reject')]
for m in methods:assert counts['37','focus',m]=={'Accept':42,'Reject':598}
for n,rows in [('Grid_697.csv',grid),('Crossings_697.csv',deltas)]:
 if '--out' in sys.argv:
  with (Path(sys.argv[sys.argv.index('--out')+1])/n).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 else:assert list(read(n))==[{k:str(v) for k,v in r.items()} for r in rows]
for m,v in wd.items():print(m,'D median',float(statistics.median(v)),'arm width vs Hybrid',dict(comp[m]))
for fam in ['DINO','RT']:
 c=(fam,'val','Car','100','1149017');y0=natives[name(c)]
 b={(r['quantity'],r['method']):exact(r,('L','U')) for r in read('LARGE_PAIRED_BOUNDS.csv') if r['family']==fam}
 out=[]
 for a in arms:
  l,h=b[a,'Hybrid'];x,y=b[a,'Enumeration'];assert l<=x<=y<=h
  for t in map(Q,['0','1/4','1/2','1']):
   z=dec(l-y0,h-y0,t);assert z==dec(x-y0,y-y0,t)!='Abstain';out.append(z)
 print(fam,'large domain',Counter(out))
for r in read('EV2_HISTORICAL_HYBRID_RESULTS.csv'):
 l,u=exact(r);assert float(u-l)==float(r['width'])
print('Verified',sum(map(len,vals.values())),'arm replays from 37 and 697 including the separate Car subset,',len(grid),'primary-panel questions on the 697 grid.')
