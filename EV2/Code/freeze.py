"""Raw, per-source, per-image FP32 outputs and native joint detections."""
from data import *
import torch,torchvision,time,io,resource
from PIL import Image
from recodit.operators import xyxy
from torchvision.transforms import functional as TF

def build_rt(code,classes):
 up=ROOT/'Models/RT-DETR-main/rtdetr_pytorch'
 sys.path.insert(0,str(up))
 from rt_compat import YAMLConfig,mscoco_label2category
 assert [mscoco_label2category[i] for i in range(80)]==classes
 cfg=up/f'configs/rtdetr/rtdetr_r{code[1:]}vd_6x_coco.yml'
 conf=YAMLConfig(str(cfg))
 conf.yaml_cfg['PResNet']['pretrained']=False
 model=conf.model;post=conf.postprocessor
 assert post.num_top_queries==300 and post.remap_mscoco_category and post.use_focal_loss
 ck=ROOT/f'Models/{code}.pth'
 state=torch.load(ck,map_location='cpu',weights_only=True)
 print('state',list(state)[:5])
 state=state['ema']['module'] if 'ema' in state else state.get('model',state)
 model.load_state_dict(state,strict=True)
 actual=model.state_dict()
 assert set(state)<=set(actual)
 missing=sorted(set(actual)-set(state))
 modules=dict(model.named_modules())
 for k in missing:
  layer,field=k.rsplit('.',1)
  assert field=='num_batches_tracked' and isinstance(modules[layer],torch.nn.modules.batchnorm._BatchNorm) and actual[k].numel()==1 and actual[k].item()==0,k
 for k,v in state.items():assert torch.equal(actual[k],v) and torch.isfinite(v).all(),k
 Path(f'Assets/bn_counters_{code}.json').write_text(json.dumps(missing,indent=2))
 print('all supplied tensors identical, defaulted BN counters:',len(missing),flush=True)
 meta=dict(code=code,sha256=sha(ck),bytes=ck.stat().st_size,backbone='PResNet'+code[1:],dataset='COCO 6x from Paddle',queries=300,classes=80,decoder_layers=conf.yaml_cfg['RTDETRTransformer']['num_decoder_layers'],params=sum(t.numel() for t in model.parameters()),tensor_keys=len(state),bn_counter_defaults=len(missing),load='strict+all_supplied_tensors_identical',config=sha(cfg),torch=torch.__version__,torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(),commit='0e359ab8821311d31108c3956111bf261a556056')
 Path(f'Assets/model_{code}.json').write_text(json.dumps(meta,indent=2))
 save(f'Assets/shapes_{code}.csv',[dict(name=k,shape='x'.join(map(str,t.shape)),dtype=t.dtype) for k,t in model.state_dict().items()])
 return model.eval().requires_grad_(False).cuda(),post.eval().cuda()
def cached(code):
 old={};report=[]
 if os.getenv('FRESH')=='1':return old
 meta=json.loads(Path(f'Assets/model_{code}.json').read_text())
 assert meta==json.loads((EV1/f'Assets/model_{code}.json').read_text())
 for tag in ['dev','pilot_ref','final_ref','natural','challenge']:
  info=read(EV1/f'Assets/freeze_{tag}_{code}.csv')[0];f=EV1/f'FrozenOutputs/{tag}_{code}.npz'
  assert info['sha256']==sha(f)
  with np.load(f) as a:
   assert str(a['source'])==code and np.array_equal(a['slots'],np.arange(900)) and list(a['categories'])==[3,1,62]
   assert list(a['images'])==[int(i['image']) for i in read('Assets/EV1_FROZEN_SPLITS.csv') if i['split']==tag]
   for i,l,b,s,wh in zip(*[a[u] for u in ('images','pred_logits','pred_boxes','class_scores','wh')],strict=True):
    assert int(i) not in old
    old[int(i)]=(l,b,s,wh)
  report.append(info)
 assert len(old)==1424
 save(f'Assets/reuse_{code}.csv',report)
 return old
@torch.inference_mode()
def main(code):
 torch.set_num_threads(1);torch.manual_seed(20261212)
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 rows=read('EV2_FROZEN_SPLITS.csv');classes=[int(r['id']) for r in read('Assets/categories.csv')]
 rt=code.startswith('R'); q,n=(300,80) if rt else (900,91)
 if rt:
  model,post=build_rt(code,classes)
  def transform(im):return TF.pil_to_tensor(TF.resize(im,[640,640])).float().mul_(1./255)[None].cuda()
  old={}
 else:
  from dino import build,transform
  model,post=build(code);assert post.num_select==300 and post.nms_iou_threshold<0
  old=cached(code)
 mapping=np.array(classes if rt else range(91))
 target=Path('FrozenOutputs')/code;target.mkdir(exist_ok=True)
 archives={t:ZipFile(DATA/(t+'.zip')) for t in ('val2017','train2017')}
 sha_model=json.loads(Path(f'Assets/model_{code}.json').read_text())['sha256']
 blocks=[];repeat=False
 for start in range(0,len(rows),64):
  sub=rows[start:start+64];path=target/f'{start:05}.npz';meta=path.with_suffix('.json')
  ids=[int(r['image']) for r in sub]
  if meta.exists():
   rec=json.loads(meta.read_text());assert rec['sha256']==sha(path) and rec['model']==sha_model
   with np.load(path) as z:assert list(z['images'])==ids
   blocks.append(rec);continue
  store=defaultdict(list);elapsed=time.perf_counter();tinfer=0;reuse=0;tpost=0
  for i,r in zip(ids,sub):
   w,h=int(r['width']),int(r['height'])
   if i in old:
    l,b,s,wh=old[i];assert list(wh)==[w,h]
    l,b=[torch.from_numpy(x).cuda() for x in (l,b)];reuse+=1
   else:
    raw=archives[r['member'].split('/')[0]].read(r['member'])
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    im=Image.open(io.BytesIO(raw)).convert('RGB');assert im.size==(w,h)
    x=transform(im);torch.cuda.synchronize()
    t=time.perf_counter();out=model(x);torch.cuda.synchronize();tinfer+=time.perf_counter()-t
    if not repeat:
     again=model(x);assert all(torch.equal(out[k],again[k]) for k in ('pred_logits','pred_boxes'));repeat=True
    l=out['pred_logits'][0];b=out['pred_boxes'][0]
   assert l.shape==(q,n) and b.shape==(q,4) and l.dtype==b.dtype==torch.float32
   assert torch.isfinite(l).all() and torch.isfinite(b).all() and (b>=0).all() and (b<=1).all() and (b[:,2:]>0).all()
   xyxy(b.cpu().numpy().astype(float)*[w,h,w,h])
   t=time.perf_counter()
   sc=l.sigmoid()
   if i in old:assert np.array_equal(sc[:,[3,1,62]].cpu().numpy(),s)
   res=post(dict(pred_logits=l[None],pred_boxes=b[None]),torch.tensor([[w,h] if rt else [h,w]],device='cuda'))[0]
   values,ix=torch.topk(sc.reshape(1,-1),300)
   assert torch.equal(res['scores'],values[0]) and np.array_equal(mapping[ix[0].cpu().numpy()%n],res['labels'].cpu().numpy())
   slot=ix[0]//n
   corners=torchvision.ops.box_convert(b[slot],'cxcywh','xyxy')*torch.tensor([w,h,w,h],device='cuda')
   assert torch.equal(res['boxes'],corners)
   tpost+=time.perf_counter()-t
   for k,v in dict(pred_logits=l,pred_boxes=b,class_scores=sc,labels=res['labels'],scores=res['scores'],boxes=res['boxes'],native_slots=slot).items():store[k].append(v.cpu().numpy())
   store['wh'].append([w,h])
  with path.with_suffix('.tmp').open('wb') as f:np.savez(f,images=ids,slots=np.arange(q),categories=mapping,source=code,**store)
  path.with_suffix('.tmp').replace(path)
  rec=dict(source=code,model=sha_model,start=start,count=len(ids),reuse=reuse,forward_s=tinfer,post_check_s=tpost,elapsed_s=time.perf_counter()-elapsed,sha256=sha(path),rss=resource.getrusage(0).ru_maxrss,cuda_alloc=torch.cuda.max_memory_allocated())
  meta.write_text(json.dumps(rec));blocks.append(rec)
  print(code,start,len(ids),reuse,round(rec['elapsed_s'],3),flush=True)
 save(f'Assets/blocks_{code}.csv',blocks)
if __name__=='__main__':main(sys.argv[1])
