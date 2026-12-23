"""Aggregate the original per-category metrics after public_run.py both --all-cells."""
from data import *
def main():
 save('NativeEvaluation/EV2_CLASS_AP.csv',[row for code in sum(FAMS.values(),()) for row in read('NativeEvaluation/'+code+'_80.csv')])
 stats=[];dist=[]
 for fam in FAMS:
  for tag in ['dev','val','unseen']:
   for cat in list(CATS)[:1 if tag=='unseen' else len(CATS)]:
    prefix=f'Supports/{fam}_{tag}_{cat}';r=read(prefix+'_stats.csv')[0]
    assert int(r['candidates'])==int(r['images'])*(900 if fam=='DINO' else 300)
    stats.append(r);objects=read(prefix+'_objects.csv')
    for side in 'sx':
     for subset in ('all_linked','matched'):
      rows=[v for v in objects if v.get('stratum')==side and (subset=='all_linked' or v['status']=='matched')]
      for key in ('area_box','iou_A','iou_B','rank_A','rank_B','score_A','score_B','competitors','absolute'):
       a=np.array([float(v[key]) for v in rows])
       dist.append(dict(family=fam,panel=tag,category=cat,stratum=side,subset=subset,metric=key,n=len(a),mean=a.mean(),q25=np.quantile(a,.25),median=np.median(a),q75=np.quantile(a,.75)))
 save('EV2_SUPPORT_STATISTICS.csv',stats);save('Supports/EV2_DISTRIBUTIONS.csv',dist)
if __name__=='__main__':main()
