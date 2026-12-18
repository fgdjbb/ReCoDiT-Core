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
CATS={'Car':3,'Person':1,'Chair':62,'Bicycle':2,'Motorcycle':4,'Bus':6,'Truck':8,'Dog':18,'Bottle':44,'Dining table':67}
SEED=20261217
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
 assert {r['name'].capitalize():r['id'] for r in d['categories'] if r['id'] in CATS.values()}==CATS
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
FAMS={'DINO':('0011','0033'),'RT':('R18','R34')}
EV1=Path(os.getenv('EV1',ROOT.parent/'ReCoDiT_EV1_External_Validation'))
def splits():
 rows=read('EV2_FROZEN_SPLITS.csv')
 return {tag:[int(r['image']) for r in rows if r['split']==tag] for tag in ('dev','ref','val')}
def main():
 images,byid,audit,scores,licenses=load()
 save('EV2_IMAGE_COVERAGE_AUDIT.csv',audit); save('Assets/licenses.csv',licenses)
 with ZipFile(DATA/'annotations_trainval2017.zip') as z:d=json.loads(z.read('annotations/instances_train2017.json'))
 tr={r['id']:r for r in d['images']};assert len(tr)==118287 and set(tr).isdisjoint(images)
 count=Counter();bad=set()
 for a in d['annotations']:
  i=a['image_id'];c=a['category_id'];u=tr[i];x,y,w,h=a['bbox']
  if a.get('iscrowd') or a.get('ignore') or min(x,y)<0 or min(w,h,a['area'])<=0 or x+w>u['width']+1e-6 or y+h>u['height']+1e-6:bad.add((i,c))
  count[i,c]+=1
 old={int(r['image']) for r in read('Assets/EV1_FROZEN_SPLITS.csv')}
 assert len(old)==1424 and old<=images.keys()
 def draw(key,pool,n):return sorted(pool,key=lambda i:hashlib.sha256(f'{SEED}/{key}/{i}'.encode()).digest())[:n]
 dev={}
 for cat,c in CATS.items():
  sel=draw('dev/'+cat,[i for i in tr if i not in dev and (i,c) not in bad and count[i,c]>=2],20)
  assert len(sel)==20
  dev.update(dict.fromkeys(sel,cat))
 ref=draw('ref',tr.keys()-dev.keys(),256)
 rows=[]
 for tag,ids in [('dev',list(dev)),('ref',ref),('val',sorted(images))]:
  pool='val2017' if tag=='val' else 'train2017'
  with ZipFile(DATA/(pool+'.zip')) as z:
   for j,i in enumerate(ids):
    info=(images if tag=='val' else tr)[i]
    member=pool+'/'+info['file_name']
    rows.append(dict(split=tag,index=j,image=i,member=member,sha256=hashlib.sha256(z.read(member)).hexdigest(),width=info['width'],height=info['height'],license=info['license'],ev1=int(i in old),quota=dev.get(i,''),batch=j//16 if tag=='ref' else ''))
 assert len(set(t['image'] for t in rows))==len(rows)==5456
 save('EV2_FROZEN_SPLITS.csv',rows)
 with ZipFile(DATA/'annotations_trainval2017.zip') as z:
  for tag,ids in [('dev',dev),('val',images)]:
   src=d if tag=='dev' else json.loads(z.read('annotations/instances_val2017.json'))
   ann=[{k:r[k] for k in ('id','image_id','category_id','bbox','area','iscrowd','ignore') if k in r} for r in src['annotations'] if r['image_id'] in ids and r['category_id'] in CATS.values()]
   Path(f'Assets/{tag}_ordinary_input.json').write_text(json.dumps(ann))
  save('Assets/categories.csv',sorted(src['categories'],key=lambda x:x['id']))
 for j,b in [(8,2),(16,3)]:
  opts=[dict(z=n,batches='|'.join(map(str,x)),images=16*len(x)) for n,x in enumerate(itertools.chain.from_iterable(itertools.combinations(range(j),k) for k in range(b+1)))]
  save(f'ReferenceCatalogues/{len(opts)}.csv',opts)
 print('disjoint',len(dev),len(ref),len(images),len(images.keys()-old))
 for c in CATS:
  a=[r for r in audit if r['category']==c];print(c,[sum(x[k] for x in a) for k in ['eligible','ordinary','negative']])
if __name__=='__main__':main()
