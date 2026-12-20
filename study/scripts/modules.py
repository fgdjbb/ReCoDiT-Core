"""Isolated offline forward only. Inputs are SHA-pinned, read with weights_only."""
from native import *
from point import score
import torch,torchvision,io,runpy,argparse
from torchvision.transforms import functional as tf
from PIL import Image
from unittest.mock import patch
from contextlib import contextmanager
from copy import deepcopy
import socket
def offline(*args,**kwargs):raise RuntimeError('network disabled during inference')
def install(fam):
 torch.set_num_threads(1);torch.manual_seed(20261212)
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 root=EV2/'Models'/('RT-DETR-main' if fam=='RT' else 'DINO-d84a491d41898b3befd8294d1cf2614661fc0953')
 socket.socket.connect=offline
 if fam=='RT':
  root=root/'rtdetr_pytorch'
  sys.path.insert(0,str(root.resolve()))
  from torchvision import tv_tensors
  from torchvision.transforms import v2
  torchvision.datapoints=tv_tensors
  tv_tensors.BoundingBox=tv_tensors.BoundingBoxes
  v2.ToImageTensor=v2.ToImage;v2.ConvertDtype=v2.ToDtype;v2.SanitizeBoundingBox=v2.SanitizeBoundingBoxes
 else:
  sys.path[:0]=[str(root.resolve()),str((root/'models/dino/ops').resolve())]
 return root
def model_for(root,fam,code):
 weights=(EV2/'Models'/f'DINO_{code}.pth' if fam=='DINO' else EV2/'Models'/f'{code}.pth')
 pin=json.loads((EV2/f'Assets/model_{code}.json').read_text())
 assert hashlib.sha256(weights.read_bytes()).hexdigest()==pin['sha256']
 if fam=='RT':
  from src.core import YAMLConfig
  cfg=root/f'configs/rtdetr/rtdetr_r{code[1:]}vd_6x_coco.yml'
  assert hashlib.sha256(cfg.read_bytes()).hexdigest()==pin['config']
  config=YAMLConfig(str(cfg.resolve()));config.yaml_cfg['PResNet']['pretrained']=False
  model=config.model;post=config.postprocessor
  st=torch.load(weights,map_location='cpu',weights_only=True)
  dd=st['ema']['module'] if 'ema' in st else st.get('model',st)
 else:
  from models import build_dino
  cfg=root/'config/DINO/DINO_4scale.py'
  assert hashlib.sha256(cfg.read_bytes()).hexdigest()==pin['config']
  args=argparse.Namespace(**{k:v for k,v in runpy.run_path(str(cfg)).items() if not k.startswith('_')},device='cuda',dataset_file='coco')
  with patch('models.dino.backbone.is_main_process',return_value=False):model,_,postd=build_dino(args)
  post=postd['bbox']
  with torch.serialization.safe_globals([argparse.Namespace]):st=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
  assert st['epoch']==int(code)
  dd=st['model']
 model.load_state_dict(dd,strict=True)
 actual=model.state_dict()
 assert not set(dd)-set(actual)
 assert all(k.endswith('.num_batches_tracked') and actual[k].item()==0 for k in set(actual)-set(dd))
 assert all(torch.equal(v,actual[k]) and torch.isfinite(v).all() for k,v in dd.items())
 print('validated',code,len(dd),len(actual),flush=True)
 return model.eval().requires_grad_(False).cuda(),post.eval().cuda()
@contextmanager
def switched(fam,a,b,arm):
 swaps=[]
 def put(o,key,v):
  if isinstance(key,int):swaps.append((o,key,o[key]));o[key]=v
  else:swaps.append((o,key,getattr(o,key)));setattr(o,key,v)
 try:
  if arm in ['cls','readout','self']:
   if fam=='RT':put(a.decoder.dec_score_head,-1,b.decoder.dec_score_head[-1])
   else:put(a.class_embed,-1,b.class_embed[-1])
  if arm in ['box','readout','self']:
   if fam=='RT':put(a.decoder.dec_bbox_head,-1,b.decoder.dec_bbox_head[-1])
   else:put(a.bbox_embed,-1,b.bbox_embed[-1])
  if arm=='selector':
   if fam=='RT':put(a.decoder,'enc_score_head',b.decoder.enc_score_head)
   else:put(a.transformer,'enc_out_class_embed',b.transformer.enc_out_class_embed)
  if arm=='query':
   assert fam=='DINO' and a.transformer.tgt_embed is not None and a.transformer.embed_init_tgt
   put(a.transformer,'tgt_embed',b.transformer.tgt_embed)
  if arm=='decoder':
   if fam=='RT':put(a,'decoder',b.decoder)
   else:
    put(a.transformer,'decoder',b.transformer.decoder)
    for h in ['bbox_embed','class_embed']:put(a,h,getattr(b,h))
  yield
 finally:
  for o,key,old in reversed(swaps):
   if isinstance(key,int):o[key]=old
   else:setattr(o,key,old)
def prepare(pil,rt):
 if rt:return tf.pil_to_tensor(tf.resize(pil,[640,640])).float().mul_(1./255)[None].cuda()
 w,h=pil.size;size=min(800,round(1333*min(w,h)/max(w,h))) if max(w,h)*800/min(w,h)>1333 else 800
 dims=(int(size*h/w),size) if w<h else (size,int(size*w/h))
 return tf.normalize(tf.to_tensor(tf.resize(pil,dims)),[.485,.456,.406],[.229,.224,.225])[None].cuda()
@torch.inference_mode()
def run(fam,n):
 rt=fam=='RT';root=install(fam);start=time.perf_counter()
 codes=MODELS[fam]
 (a,post),(b,postb)=[model_for(root,fam,x) for x in codes]
 print('setup',time.perf_counter()-start,'s',flush=True)
 rows=read(EV2/'EV2_FROZEN_SPLITS.csv')[456:456+n]
 archive=ZipFile(COCO17/'val2017.zip')
 expected=[]
 for code in codes:
  p=EV2/'FrozenOutputs'/code
  vec=[np.load(p/'boxes.npy',mmap_mode='r')[456:456+n],np.load(p/'scores.npy',mmap_mode='r')[:,456:456+n].transpose(1,2,0)]
  with np.load(p/'joint.npz') as z:vec.extend([z[j][456:456+n] for j in ['labels','scores','boxes','native_slots']])
  expected.append(vec)
 ids=np.array([int(x['id']) for x in read(EV2/'Assets/categories.csv')]) if rt else np.arange(91)
 cats=[list(ids).index(j) for j in IDS.values()]
 arms=['A','B','self','cls','box','readout','selector','decoder']+([] if rt else ['query'])
 buf={arm:defaultdict(list) for arm in arms}
 totals=Counter();dis=Counter();cur=[]
 co=ground()
 for j,row in enumerate(rows):
  if j%16==0:check();print('infer',fam,j,round(time.perf_counter()-start,1),flush=True)
  raw=archive.read(row['member']);assert hashlib.sha256(raw).hexdigest()==row['sha256']
  im=Image.open(io.BytesIO(raw)).convert('RGB');w,h=im.size
  x=prepare(im,rt)
  for arm in arms:
   model,head=(b,postb) if arm=='B' else (a,post)
   with switched(fam,a,a if arm=='self' else b,arm):
    torch.cuda.synchronize();st=time.perf_counter()
    y=model(x);pred=head(y,torch.tensor([[w,h] if rt else [h,w]],device='cuda'))[0]
    torch.cuda.synchronize();totals[arm]+=time.perf_counter()-st
    prob=y['pred_logits'][0].sigmoid();val,index=torch.topk(prob.flatten(),300)
    boxes=y['pred_boxes'][0];slots=index//len(ids)
    assert torch.equal(pred['scores'],val) and np.array_equal(ids[(index%len(ids)).cpu().numpy()],pred['labels'].cpu().numpy())
    vec=[t.cpu().numpy() for t in [boxes,prob[:,cats],pred['labels'],val,pred['boxes'],slots]]
    if arm in ['A','B','self']:
     for fi,(v,old) in enumerate(zip(vec,expected[int(arm=='B')])):
      if not np.array_equal(v,old[j]):
       dis[(arm,fi)]+=1
       if dis[(arm,fi)]==1:print('diff',arm,j,fi,float(np.max(abs(v-old[j]))),flush=True)
    if arm in ['cls','self']:assert np.array_equal(vec[0],buf['A']['xy'][j])
    if arm in ['box','self']:assert np.array_equal(vec[1],buf['A']['sc'][j])
    for tag,mat in zip(['xy','sc','lbl','val','bb','sl'],vec):buf[arm][tag].append(mat)
  if j==1 and dis:raise ArithmeticError(dis)
 stats=[];base={};imgs=np.array([int(row['image']) for row in rows])
 if dis:print('MISMATCH',dis,flush=True);raise ArithmeticError(dis)
 print('all native tensors vs frozen matched',n,flush=True)
 for arm in arms:
  vv={k:np.array(v) for k,v in buf[arm].items()}
  if arm=='A':base=vv
  joint=lambda u,i:set(zip(u['sl'][i],u['lbl'][i]))
  set_d=[len(joint(vv,i)-joint(base,i)) for i in range(n)]
  rank=lambda z:np.argsort(-z,axis=1,kind='stable')[:,:100,:]
  metrics,pr,rec,idx,eval_s=official(co,imgs,vv['lbl'],vv['val'],vv['bb'])
  stats.append(dict(family=fam,N=n,arm=arm,**dict(zip('AP AP50 AP75 APs APm APl'.split(),100*metrics)),xy_slot_changed=np.any(vv['xy']!=base['xy'],axis=-1).mean(),score_slotclass_changed=(vv['sc']!=base['sc']).mean(),top100_order_changed=(rank(vv['sc'])!=rank(base['sc'])).mean(),joint_top300_gained_mean=np.mean(set_d),joint_set_changed_images=sum(v>0 for v in set_d),forward_post_s=totals[arm],official_s=eval_s,peak_GPU_MiB=torch.cuda.max_memory_allocated()/2**20,total_s_at_row=time.perf_counter()-start))
  print('STAT',fam,arm,metrics[0]*100,flush=True)
  for key,cat in IDS.items():
   subset=pr[:,:,idx.index(cat),0,-1];subset=subset[subset>=0]
   cur.append(dict(family=fam,N=n,arm=arm,category=key,AP=float(subset.mean()*100) if len(subset) else ''))
 assert stats[0]['AP']==stats[2]['AP']
 write(f'data/modules_{fam}_{n}.csv',stats);write(f'data/modules_class_{fam}_{n}.csv',cur)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
