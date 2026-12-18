"""External pass over saved candidate-indexed TP event tables. No ranking or matching routine imported."""
import csv,json,hashlib,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import ledger
def read(path):
 with path.open() as stream:return list(csv.DictReader(stream))
@lru_cache(maxsize=4096)
def one(buf,g,n):
 p=np.frombuffer(buf,np.int32)
 assert len(p)<=g and (not len(p) or p[0]>=1 and p[-1]<=n and np.all(p[1:]>p[:-1]))
 # For each exact TP precision, update all recall gates crossed in reverse.
 top=F(0);points=F(0);i=len(p)
 for j in range(100,-1,-1):
  while i and 100*i>=j*g:
   if i*top.denominator>int(p[i-1])*top.numerator:top=F(i,int(p[i-1]))
   i-=1
  points+=top
 return points
def verify(path):
 assert __debug__
 for p,d in json.loads((path/'complete.json').read_text()).items():
  with (path/p).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d
 rec=read(path/'exact.csv')
 with np.load(path/'audit.npz') as a:
  n=int(a['N']);g=int(a['G']);pos=a['first'].copy();changes=a['changes'];assert len(changes)+1==len(rec)
  c,p=[np.unpackbits(a[k],count=int(np.prod(a['shape']))) for k in ['certain','possible']]
  assert (c<=p).all() and c.sum()<=n<=p.sum()
  assert (p[a['relevant']]==1).all()
  summary=read(path/'summary.csv')[0]
  assert (int(c.sum()),int(p.sum()))==(int(summary['C']),int(summary['P']))
 bounds={}
 with np.load(path/'events.npz') as a:
  for row in read(path/'endpoints.csv'):
   m=row['method'];pair=[dict(ap=row[k],events=[a[f'{m}_{i}_{j}'].tolist() for j in range(10)]) for i,k in enumerate(['L','U'])]
   bounds[m]=ledger.recalc(pair,g,n)
  assert len(bounds)==8
 for i,r in enumerate(rec):
  if i:pos+=changes[i-1]
  assert i==int(r['z']) and hashlib.sha256(pos.tobytes()).hexdigest()==r['tp_sha256']
  assert np.all((pos>0)&(pos<=n+1))
  ap=sum(one(np.sort(t[t<=n]).tobytes(),g,n) for t in pos)*F(10,101)
  assert str(ap)==r['AP_R'] and all(l<=ap<=u for l,u in bounds.values())
 return len(rec)
if __name__=='__main__':
 for cell in sys.argv[1:]:
  for path in sorted(Path(cell).glob('*/complete.json')):
   print(path.parent,verify(path.parent),flush=True)
