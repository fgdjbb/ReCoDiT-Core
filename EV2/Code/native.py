from data import *
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import time,resource
def view(code):
 rows=read('EV2_FROZEN_SPLITS.csv');ids=[int(r['image']) for r in rows]
 f=Path('FrozenOutputs')/code
 blocks=read(f'Assets/blocks_{code}.csv')
 meta=json.loads(Path(f'Assets/model_{code}.json').read_text())
 q=meta['queries']
 sc=np.empty((len(CATS),len(rows),q),np.float32)
 box=np.empty((len(rows),q,4),np.float32)
 fields=defaultdict(list)
 j=0
 for b in blocks:
  i=int(b['start']);l=int(b['count']);assert i==j;j=i+l
  p=f/f'{i:05}.npz';assert sha(p)==b['sha256'] and b['model']==meta['sha256']
  with np.load(p) as v:
   assert list(v['images'])==ids[i:j] and str(v['source'])==code and np.array_equal(v['slots'],np.arange(q))
   ix=[list(v['categories']).index(c) for c in CATS.values()]
   sc[:,i:j]=v['class_scores'][:,:,ix].transpose(2,0,1);box[i:j]=v['pred_boxes']
   for k in ('images','wh','labels','scores','boxes','native_slots'):fields[k].append(v[k])
 assert j==len(rows)
 np.save(f/'scores.npy',sc);np.save(f/'boxes.npy',box)
 np.savez(f/'joint.npz',**{k:np.concatenate(a) for k,a in fields.items()})
 save(f'Assets/index_{code}.csv',[dict(name=p,sha256=sha(f/p)) for p in ['scores.npy','boxes.npy','joint.npz']])
def gt():
 with ZipFile(DATA/'annotations_trainval2017.zip') as z:
  coco=COCO();coco.dataset=json.loads(z.read('annotations/instances_val2017.json'));coco.createIndex()
 return coco
def joint(code):
 with np.load(Path('FrozenOutputs')/code/'joint.npz') as x:
  return {k:v[456:] for k,v in x.items()}
def detections(ids,cats,sc,bb):
 for i,cs,ss,bs in zip(ids,cats,sc,bb,strict=True):
  for cat,s,(a,d,e,f) in zip(cs,ss,bs,strict=True):
   yield dict(image_id=i,category_id=cat,score=s,bbox=[a,d,float(np.float32(e-a)),float(np.float32(f-d))])
def main(code):
 if '--joint-only' not in sys.argv:view(code)
 coco=gt();x=joint(code)
 assert sorted(coco.imgs)==x['images'].tolist() and len(coco.imgs)==5000 and len(coco.cats)==80
 start=time.perf_counter()
 dt=coco.loadRes(list(detections(*[x[k].tolist() for k in ('images','labels','scores','boxes')])))
 ev=COCOeval(coco,dt,'bbox')
 assert ev.params.maxDets==[1,10,100] and ev.params.useCats
 ev.evaluate();ev.accumulate();ev.summarize()
 t=time.perf_counter()-start
 blocks=read(f'Assets/blocks_{code}.csv')
 # Full split straddles one 64-image block. Record actual observed split-inclusive times separately.
 recent=sum(float(b['forward_s']) for b in blocks)
 reuse=sum(int(b['reuse']) for b in blocks)
 prev=sum(float(r['time_s']) for r in read(f'Assets/reuse_{code}.csv')) if reuse else 0
 prec=ev.eval['precision']
 np.savez_compressed(f'NativeEvaluation/{code}_official.npz',precision=prec,recall=ev.eval['recall'],stats=ev.stats,categories=ev.params.catIds,images=ev.params.imgIds)
 per=[]
 for j,c in enumerate(ev.params.catIds):
  u=prec[:,:,j,0,-1];per.append(dict(model=code,category=c,name=coco.cats[c]['name'],AP=100*np.mean(u[u>=0]),native_entries=int((x['labels']==c).sum())))
 assert len(per)==80 and abs(np.mean([v['AP'] for v in per])-ev.stats[0]*100)<1e-10
 save(f'NativeEvaluation/{code}_80.csv',per)
 rec=dict(model=code,images=5000,classes=80,**dict(zip(['AP','AP50','AP75','APs','APm','APl'],100*ev.stats[:6])),queries=900 if code.isdigit() else 300,joint_top=300,maxDets='1/10/100',detections=x['labels'].size,outside_coco=int((~np.isin(x['labels'],ev.params.catIds)).sum()),forward_new_s=recent,new_including_train=5456-reuse,val_reused=reuse,EV1_reused_end_to_end_s=prev,eval_s=t,rss_kib=resource.getrusage(0).ru_maxrss)
 save(f'NativeEvaluation/{code}_AP.csv',[rec]);print(rec)
if __name__=='__main__':main(sys.argv[1])
