from panel import *
from native import gt,joint
from pycocotools.cocoeval import COCOeval
from recodit.exact_ap import ap_points
from direct import canonical
def official(coco,cat,ids,groups,q,joint_mode=False):
 det=[];slots=[-1]
 for i,(ix,s,bb) in zip(ids,groups,strict=True):
  for slot,score,(x,y,a,b) in zip(ix,s,bb,strict=True):
   det.append(dict(image_id=i,category_id=cat,score=score,bbox=[x,y,a-x,b-y] if not joint_mode else [x,y,float(np.float32(a-x)),float(np.float32(b-y))]));slots.append(slot)
 dt=coco.loadRes(det);ev=COCOeval(coco,dt,'bbox')
 ev.params.catIds=[cat];ev.params.imgIds=ids;ev.evaluate();ev.accumulate()
 score=ev.eval['precision'][:,:,0,0,2].mean()*100
 labels=[];keys=[];pool=[];g=0
 for j,res in enumerate(ev.evalImgs[:len(ids)]):
  if res is None:continue
  assert res['image_id']==ids[j] and not np.any(res['dtIgnore']) and not np.any(res['gtIgnore'])
  g+=len(res['gtIds']);keys.extend(res['dtScores'])
  pool.extend(j*q+slots[idx] for idx in res['dtIds'])
  if len(res['dtIds']):labels.append(res['dtMatches']>0)
 order=np.argsort(-np.array(keys),kind='stable')
 p=np.asarray(pool)[order];tp=np.concatenate(labels,axis=1)[:,order]
 assert len(np.unique(p))==len(p)
 levels=[canonical(np.flatnonzero(t)+1,g,len(p)) for t in tp]
 c=float(ap_points(levels,'C'));assert abs(c-score)<1e-10
 return score,p,tp,g
def compare(code,cat):
 family='DINO' if code.isdigit() else 'RT';j=FAMS[family].index(code)
 d=prepare(family,cat);ids=d['ids'];v=d['ovs'][j];bank=d['banks'][j];sc=bank[...,4];q=sc.shape[1];c=CATS[cat]
 coco=gt();x=joint(code);idx=np.searchsorted(x['images'],ids)
 full=float(next(z['AP'] for z in read(f'NativeEvaluation/{code}_80.csv') if int(z['category'])==c))
 def source():
  for t in idx:
   use=x['labels'][t]==c
   yield [x[a][t][use].tolist() for a in ('native_slots','scores','boxes')]
 a,ia,ta,ga=official(coco,c,ids,source(),q,True)
 def classwise():
  for row,box in zip(sc,bank):
   ix=np.argsort(-row,kind='stable')[:100]
   yield ix.tolist(),row[ix].tolist(),xyxy(box[ix,:4]).tolist()
 b,ib,tb,gb=official(coco,c,ids,classwise(),q)
 r,h=independent.source(sc,d['refs'][j])
 ev=independent.Direct(v,100);ap,ic,tc,_=ev.run((r,h,None),())
 assert ga==gb==ev.g and np.array_equal(ib,ic)
 fl=float(ap_points([canonical(np.flatnonzero(t)+1,gb,len(ic)) for t in tc],'C'))
 def diff(p,x,q,y):return sum(len(np.setxor1d(p[s],q[t])) for s,t in zip(x,y))
 inter,pa,pb=np.intersect1d(ia,ib,return_indices=True)
 result=dict(model=code,category=cat,images=len(ids),official_all_GT=sum(a['category_id']==c for a in coco.anns.values()),ordinary_GT=gb,all_queries=sc.size,native_joint_class_candidates=int((x['labels'][idx]==c).sum()),native_after_maxDets=len(ia),classwise=len(ib),retained_both=len(inter),changed_pool_positions=int((pa!=pb).sum()),A_official=full,A_ordinary=a,B_class_COCOeval=b,C_same_R_matches_float=fl,R=float(ap),AP_R=ap,panel_delta=a-full,candidates_geometry_delta=b-a,matching_delta=fl-b,accumulation_delta=float(ap)-fl,symdiff_Aordinary_B=diff(ia,ta,ib,tb),symdiff_B_R=diff(ib,tb,ic,tc),B_R_order_equal=True)
 save(f'OfficialProtocolComparison/{code}_{cat}.csv',[result]);print(result,flush=True)
if __name__=='__main__':compare(*sys.argv[1:])
