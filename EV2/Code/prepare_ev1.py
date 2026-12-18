"""COCO val2017 ordinary-GT image-class slicing. Does not access predictions."""
import os, sys, csv, json, hashlib, math, itertools
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'Code/core'))
if not __debug__:raise RuntimeError('Run with assertions enabled')
from recodit.operators import iou
DATA=Path(os.getenv('COCO2017','COCO2017'))
CATS={'Car':3,'Person':1,'Chair':62}
SEED=20261212
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,rows):
 rows=list(rows)
 if not rows:raise ValueError(str(path)+' empty')
 with open(path,'w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  wr.writeheader();wr.writerows(rows)
def read(path):
 with open(path) as f:return list(csv.DictReader(f))
def load():
 with ZipFile(DATA/'annotations_trainval2017.zip') as z:d=json.loads(z.read('annotations/instances_val2017.json'))
 images={r['id']:r for r in d['images']}
 assert len(images)==len(d['images'])==5000 and len(set(x['id'] for x in d['annotations']))==len(d['annotations'])
 assert {r['name'].title():r['id'] for r in d['categories'] if r['id'] in CATS.values()}==CATS
 ann=defaultdict(list)
 for a in d['annotations']:
  if a['category_id'] in CATS.values():ann[a['image_id'],a['category_id']].append(a)
 byid={}; audit=[]; scores={}
 for name,c in CATS.items():
  for i,r in sorted(images.items()):
   flags=Counter(); valid=[]
   for a in sorted(ann[i,c],key=lambda a:a['id']):
    x,y,w,h=a['bbox']
    bad=not (all(map(math.isfinite,[x,y,w,h,a['area']])) and min(w,h,a['area'])>0 and min(x,y)>=0 and x+w<=r['width']+1.e-6 and y+h<=r['height']+1.e-6)
    flags['invalid']+=int(bad);flags['crowd']+=int(bool(a.get('iscrowd')));flags['ignore']+=int(bool(a.get('ignore')))
    valid.append((a['id'],[x,y,x+w,y+h]))
   ok=not any(flags.values())
   audit.append(dict(category=name,image=i,eligible=int(ok),raw=len(valid),ordinary=len(valid) if ok else 0,negative=int(ok and not valid),**{k:flags[k] for k in ('crowd','ignore','invalid')}))
   if not ok:continue
   boxes=np.array([b for a,b in valid],float).reshape(-1,4)
   byid[i,name]=([a for a,b in valid],boxes)
   scores[i,name]=(len(valid),float(np.triu(iou(boxes,boxes),1).max(initial=0)))
 return images,byid,audit,scores,d['licenses']
def splits():
 return {p:[int(r['image']) for r in read('Assets/EV1_FROZEN_SPLITS.csv') if r['split']==p] for p in ['dev','pilot_ref','final_ref','natural','challenge']}
def main():
 images,byid,audit,scores,licenses=load()
 save('Assets/slice_ledger.csv',audit); save('Assets/image_licenses.csv',licenses)
 with ZipFile(DATA/'val2017.zip') as z:
  assert sorted('val2017/'+i['file_name'] for i in images.values())==sorted(n for n in z.namelist() if n.endswith('.jpg'))
 def rng(i,key):return hashlib.sha256(f'{SEED}/{key}/{i}'.encode()).hexdigest()
 pool=set(images);fs=[]
 def choose(tag,n,key,allow=lambda i:True,cause='random'):
  ids=sorted((i for i in pool if allow(i)),key=key)[:n];assert len(ids)==n
  offset=sum(a['split']==tag for a in fs)
  for j,i in enumerate(ids,offset):
   pool.remove(i)
   fs.append(dict(split=tag,index=j,image=i,seed=SEED,rule=cause,batch=j//16 if tag.endswith('_ref') else '',license=images[i]['license'],**{c:int((i,c) in byid) for c in CATS}))
 choose('natural',480,lambda i:rng(i,'natural'))
 for tag,n in [('pilot_ref',128),('final_ref',256)]:choose(tag,n,lambda i:rng(i,tag),lambda i:all((i,c) in byid for c in CATS),'joint_eligible')
 choose('dev',20,lambda i:rng(i,'dev'))
 for c in CATS:choose('dev',60,lambda i:rng(i,'dev'+c),lambda i:scores.get((i,c),(0,0))[0]>=2,'multi_'+c)
 for c in CATS:
  choose('challenge',120,lambda i:(-scores[i,c][0],-scores[i,c][1],rng(i,'challenge'+c)),lambda i:scores.get((i,c),(0,0))[0]>=2,'count_overlap_'+c)
 assert len(set(r['image'] for r in fs))==len(fs)
 save('Assets/EV1_FROZEN_SPLITS.csv',fs)
 report=[]
 for tag,ids in {'all':list(images),**splits()}.items():
  ids=set(ids)
  for c in CATS:
   rows=[r for r in audit if r['category']==c and r['image'] in ids]
   state={k:sum(r[k] for r in rows) for k in ['eligible','ordinary','negative','crowd','ignore','invalid','raw']}
   report.append(dict(split=tag,category=c,images=len(rows),excluded=len(rows)-state['eligible'],**state))
   print(tag,c,report[-1])
 save('Assets/ordinary_stats.csv',report)
 for tag,j,b in [('pilot',8,2),('final',16,3)]:
  opts=[dict(z=n,batches='|'.join(map(str,x)),images=16*len(x)) for n,x in enumerate(itertools.chain.from_iterable(itertools.combinations(range(j),k) for k in range(b+1)))]
  assert len(opts)==(37 if j==8 else 697)
  save(f'ReferenceCatalogues/{tag}.csv',opts)
if __name__=='__main__':main()
