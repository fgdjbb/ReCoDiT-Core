"""Hold the joint candidate roster fixed while replacing only the coordinates."""
from protocol import *
from recodit.exact_ap import rational_grid,coco_grid
def run(code,cat):
 c=CATS[cat];q=900 if code.isdigit() else 300
 rows=read('EV2_FROZEN_SPLITS.csv')
 eligible={int(v['image']) for v in read('EV2_IMAGE_COVERAGE_AUDIT.csv') if v['category']==cat and v['eligible']=='1'}
 sel=[j for j,r in enumerate(rows) if int(r['image']) in eligible];ids=sorted(eligible)
 assert ids==[int(rows[j]['image']) for j in sel]
 bank,ref=source(code,sel,cat,rows);x=joint(code)
 use=np.array(sel)-456
 def canonical_joint():
  for t,row in zip(use,bank):
   ok=x['labels'][t]==c;slots=x['native_slots'][t][ok]
   assert np.array_equal(row[slots,4],x['scores'][t][ok])
   yield slots.tolist(),x['scores'][t][ok].tolist(),xyxy(row[slots,:4]).tolist()
 coco=gt()
 a,ia,ta,ga=official(coco,c,ids,canonical_joint(),q)
 old=read(f'OfficialProtocolComparison/{code}_{cat}.csv')[0]
 assert int(old['native_after_maxDets'])==len(ia)
 row={**old,'A_ordinary_canonical_boxes':a,'coordinates_only':a-float(old['A_ordinary']),'classwise_after_geometry':float(old['B_class_COCOeval'])-a}
 if cat=='Bottle':
  family='DINO' if code.isdigit() else 'RT'
  d=prepare(family,cat);v=d['ovs'][FAMS[family].index(code)]
  ev=independent.Direct(v,100);r,h=independent.source(bank[...,4],ref)
  ap,ix,tp,_=ev.run((r,h,None),())
  assert str(ap)==old['AP_R'] and ga==860
  parts=[]
  for level,line in enumerate(tp):
   pos,count,g=canonical(np.flatnonzero(line)+1,ga,len(ix))
   cr=coco_grid(pos,count,g);rr=rational_grid(pos,count,g)
   for j in range(101):
    diff=float(rr[j])-cr[j]
    if abs(diff)>1e-12:
     assert j in (35,70,95)
     parts.append(dict(model=code,iou_index=level,gate=j,minimum_tp_R=j*g//100,minimum_tp_C=int(np.searchsorted(np.arange(g+1)/g,np.linspace(0,1,101)[j])),precision_R=rr[j],precision_C=cr[j],AP_delta=diff*10/101))
  assert abs(sum(z['AP_delta'] for z in parts)-float(old['accumulation_delta']))<1e-10
  save(f'OfficialProtocolComparison/gates_{code}.csv',parts)
 return row
if __name__=='__main__':
 entries=[]
 for c in ['0011','0033','R18','R34']:
  for cat in CATS:
   row=run(c,cat);entries.append(row)
   print(c,cat,row['coordinates_only'],row['classwise_after_geometry'],flush=True)
 save('EV2_STANDARD_VS_R_PROTOCOL.csv',entries)
 save('OfficialProtocolComparison/Bottle_gate_differences.csv',[r for p in sorted(Path('OfficialProtocolComparison').glob('gates*.csv')) for r in read(p)])
