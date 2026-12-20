"""T07 inference. Never deserialize a checkpoint as a Python program. No engine or train imports."""
import qr_get as src
import detr_eval as de
from detr_eval import *
import ast,types,sys,os
folder=Path('work/repositories/T07/cascade_dn_detr').resolve()
outdir=Path('data/qr')
def construct(smoke=False):
 socket.socket.connect=offline
 torch.set_num_threads(1);torch.manual_seed(20261219)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 z=folder.parent.with_suffix('.zip')
 assert hashlib.sha256(z.read_bytes()).hexdigest()=='f6b95efd0892dff9b297ca9a91bbd1fe511d4dcee71bb1dc8106c62e81ffa401'
 with ZipFile(z) as fh:
  for p in folder.rglob('*.py'):assert p.read_bytes()==fh.read(fh.namelist()[0]+str(p.relative_to(folder.parent)))
 with ZipFile(z) as one,ZipFile(EV2/'Models/dino.zip') as two:
  for n in one.namelist():
   if '/ops/src/' in n and not n.endswith('/') or n.endswith('ms_deform_attn_func.py'):
    m,=[k for k in two.namelist() if k.endswith(n[n.index('/ops/'):])]
    assert one.read(n)==two.read(m)
 sys.path[:0]=[str(folder),str((EV2/'Models/DINO-d84a491d41898b3befd8294d1cf2614661fc0953/models/dino/ops').resolve())]
 # Only R50 is exercised. Avoid loading Swin and its machine-specific sys.path tweaks.
 name='models.cascade_dn_detr.swin_transformer'
 stub=types.ModuleType(name);stub.build_swin_transformer=offline
 sys.modules[name]=stub
 from models import build_cascade_dn_detr
 p=folder/'main.py'
 fn=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='get_args_parser')
 ns=dict(argparse=argparse)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns)
 args=ns['get_args_parser']().parse_args('-m cascade_dn_detr --dataset_file coco --batch_size 1 --epochs 12 --lr_drop 10 --transformer_activation relu --num_workers 4 --use_dn --cascade_attn --save_checkpoint_interval 10 --eval'.split())
 with patch('models.cascade_dn_detr.backbone.is_main_process',return_value=False):
  net,_,op=build_cascade_dn_detr(args)
 assert args.num_queries==args.num_select==300
 print('built',flush=True)
 if not smoke:
  pt=src.P/'coco.pth'
  assert hashlib.sha256(pt.read_bytes()).hexdigest()==src.h
  print('Unpickler globals',torch.serialization.get_unsafe_globals_in_checkpoint(pt),flush=True)
  with torch.serialization.safe_globals([argparse.Namespace]):
   st=torch.load(pt,map_location='cpu',weights_only=True)['model']
  net.load_state_dict(st,strict=True)
  for k,v in net.state_dict().items():assert torch.isfinite(v).all() and torch.equal(st[k],v)
  print('loaded',len(st),flush=True)
 return net.eval().requires_grad_(False).cuda(),op['bbox'].cuda().eval(),args
@torch.inference_mode()
def forward(smoke=False,offset=0):
 start=time.perf_counter();net,op,args=construct(smoke)
 rows=read(EV2/'EV2_FROZEN_SPLITS.csv');files=rows[:456]+rows[456+offset:712+offset];assert [r['split'] for r in files]==['dev']*200+['ref']*256+['val']*256
 z=[ZipFile(COCO17/f'{nm}2017.zip') for nm in ['train','val']]
 ids=[int(r['image']) for r in files[456:]];gt=ground()
 keep={q:defaultdict(list) for q in de.tasks[:2]}
 init=time.perf_counter()-start
 shared=0;tim=Counter();changed=0
 for j,r in enumerate(files):
  if j%32==0:check();print(j,round(time.perf_counter()-start,1),flush=True)
  raw=z[int(j>=456)].read(r['member']);assert hashlib.sha256(raw).hexdigest()==r['sha256']
  im=Image.open(io.BytesIO(raw)).convert('RGB');w,h=im.size
  x=prepare(im,False);size=torch.tensor([[h,w]],device='cuda')
  trg=[dict(size=torch.tensor(x.shape[-2:],device='cuda'),orig_size=size[0])]
  torch.cuda.synchronize();t=time.perf_counter();y,mask=net(x,dn_args=(trg,args.num_patterns));torch.cuda.synchronize();tim['infer']+=time.perf_counter()-t
  bb=y['pred_boxes'][0].cpu().numpy()
  assert bb.shape==(300,4) and np.isfinite(bb).all() and (bb[:,2:]>0).all()
  p=y['pred_logits'].sigmoid();q=y['pred_logits_iou'].sigmoid();top=[]
  assert p.shape==(1,300,91) and q.shape==(1,300,1)
  for key,prob,outs in [(de.tasks[0],p,{**y,'pred_logits_iou':torch.full_like(q,torch.inf)}),(de.tasks[1],p*q,y)]:
   t=time.perf_counter();pred=op(outs,size)[0];torch.cuda.synchronize();tim[key]+=time.perf_counter()-t
   a,b=torch.topk(prob.flatten(),args.num_select)
   assert torch.equal(a,pred['scores']) and torch.equal(b%91,pred['labels'])
   v=keep[key];v['xy'].append(bb);v['sc'].append(prob[0,:,list(IDS.values())].cpu().numpy())
   if j>=456:
    top.append(set(b.tolist()))
    boxes=pred['boxes'].cpu();boxes[:,2:]-=boxes[:,:2]
    for c,s,rect in zip(pred['labels'].cpu().tolist(),a.tolist(),boxes.tolist()):
     v['detections'].append(dict(image_id=int(r['image']),category_id=c,score=s,bbox=rect))
  if j>=456:
   shared+=len(top[0]&top[1]);changed+=int(top[0]!=top[1])
  if smoke:print('ok',flush=True);return
 for f in z:f.close()
 native=[];details=[]
 for key,tag in zip(de.tasks,['class','class_iou']):
  v=keep[key]
  for field in ['xy','sc']:v[field]=np.array(v[field])
  met,pr,cats,dt=coco(gt,v.pop('detections'),ids)
  native.append(dict(score=tag,dev=200,ref=256,val=256,AP=100*met[0],AP50=100*met[1],AP75=100*met[2],changed_val=changed,retained_val=shared,base_val=256*300,group_setup=init,inference=tim['infer'],post=tim[key],eval_s=dt,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,sha256=hashlib.sha256(v['xy'].tobytes()+v['sc'].tobytes()).hexdigest()))
  for cat,idx in IDS.items():
   u=pr[:,:,list(cats).index(idx),0,-1]
   if (u>=0).any():details.append(dict(score=tag,cat=cat,AP=100*u[u>=0].mean()))
 write(outdir/'native.csv',native);write(outdir/'classes.csv',details)
 return files,keep
if __name__=='__main__':
 outdir.mkdir(exist_ok=True)
 de.DST=outdir
 if 'smoke' in sys.argv:forward(True)
 elif 'load' in sys.argv:construct()
 else:
  de.compare(*forward())
  for r in read(outdir/'arms.csv'):
   if r['arm'] in ['SS','XX']:assert r['slot_diag']==r['raw'] and int(r['wrong_address'])==0
