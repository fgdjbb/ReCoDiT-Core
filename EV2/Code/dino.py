"""Raw DINO outputs. Joint top-300 is only used for the separate smoke test."""
from data import *
import argparse, io, runpy, time, resource
from unittest.mock import patch
from PIL import Image
import torch, torchvision
import torchvision.transforms.functional as TF
UP=Path(os.getenv("DINO_HOME",EV1))/'Models/DINO-d84a491d41898b3befd8294d1cf2614661fc0953'
sys.path[:0]=[str(UP),str(UP/'models/dino/ops')]
from models import build_dino
from recodit.operators import xyxy
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
def transform(im):
 w,h=im.size
 size=min(800,round(1333*min(w,h)/max(w,h))) if max(w,h)*800/min(w,h)>1333 else 800
 dims=(int(size*h/w),size) if w<h else (size,int(size*w/h))
 return TF.normalize(TF.to_tensor(TF.resize(im,dims)),[.485,.456,.406],[.229,.224,.225])[None].cuda()
def build(code):
 ck=Path(os.getenv("DINO_HOME",EV1))/Path(f'Models/DINO_{code}.pth')
 digest=sha(ck)
 if code=='0011':assert digest=='0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a'
 if code=="0033":assert digest=="dca4f546e27803b2b6670b24c4f1de7805d747ff3d55b6b09e9dda72e4bb941b"
 with ZipFile(ck) as z:assert z.testzip() is None
 with torch.serialization.safe_globals([argparse.Namespace]):
  state=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
 assert state['epoch']==int(code) and state['args'].num_queries==900
 config=UP/'config/DINO/DINO_4scale.py'
 args=argparse.Namespace(**{k:v for k,v in runpy.run_path(str(config)).items() if not k.startswith('_')},device='cuda',dataset_file='coco')
 with patch('models.dino.backbone.is_main_process',return_value=False):model,_,post=build_dino(args)
 model.load_state_dict(state['model'],strict=True)
 model.eval().requires_grad_(False)
 for k,t in model.state_dict().items():assert torch.equal(t,state['model'][k]) and torch.isfinite(t).all(),k
 save(f'Assets/shapes_{code}.csv',[dict(name=k,shape='x'.join(map(str,t.shape)),dtype=t.dtype) for k,t in model.state_dict().items()])
 meta=dict(code=code,sha256=digest,bytes=ck.stat().st_size,epoch_index=state['epoch'],planned=state['args'].epochs,dataset=state['args'].dataset_file,backbone=state['args'].backbone,queries=args.num_queries,classes=args.num_classes,params=sum(t.numel() for t in model.parameters()),tensor_keys=len(state['model']),load='strict+tensor_equality',config=sha(config),torch=torch.__version__,torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(),commit=UP.name[5:])
 print(meta,flush=True);Path(f'Assets/model_{code}.json').write_text(json.dumps(meta,indent=2))
 return model.cuda(),post['bbox']
