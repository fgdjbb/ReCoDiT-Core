"""Official val2017 evaluator. No write to dataset, no serialized detections."""
from inputs import *
from zipfile import ZipFile
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import importlib.metadata as md,resource,sys
COCO17=Path(os.environ.get('COCO2017','COCO2017')).resolve()
def ground():
 with ZipFile(COCO17/'annotations_trainval2017.zip') as z:gt=json.loads(z.read('annotations/instances_val2017.json'))
 coco=COCO();coco.dataset=gt;coco.createIndex()
 return coco
def official(coco,images,labels,scores,boxes):
 assert labels.shape==scores.shape==(len(images),300)
 assert boxes.shape==(len(images),300,4)
 records=[]
 for im,cat,sc,bb in zip(images.tolist(),labels.tolist(),scores.tolist(),boxes.tolist()):
  for c,x,t in zip(cat,sc,bb):
   l,u,r,d=t
   records.append(dict(image_id=im,category_id=c,score=x,bbox=[l,u,float(np.float32(r-l)),float(np.float32(d-u))]))
 t0=time.perf_counter()
 ev=COCOeval(coco,coco.loadRes(records),'bbox')
 ev.params.imgIds=list(map(int,images));ev.evaluate();ev.accumulate();ev.summarize()
 return ev.stats,ev.eval['precision'],ev.eval['recall'],ev.params.catIds,time.perf_counter()-t0
