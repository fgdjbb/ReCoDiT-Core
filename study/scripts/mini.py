from point import *
def compute():
 rows=[]
 for fam in MODELS:
  for cat in IDS:
   d=load(2,fam,cat,'val')
   imgs={int(r['image']) for r in read(EV2/'EV2_FROZEN_SPLITS.csv')[456:456+256]}
   sel=[j for j,im in enumerate(d['ids']) if im in imgs]
   assert sel==list(range(len(sel)))
   u=len(sel)
   d['sc']=[z[:u] for z in d['sc']];d['ovs']=[z[:u] for z in d['ovs']]
   d['pairs']=d['pairs'][d['pairs'][:,0]<u]
   for k in [100,20]:
    native=[score(ov,-sc,k) for ov,sc in zip(d['ovs'],d['sc'])]
    z=dict(fam=fam,cat=cat,N=u,K=k,pairs=len(d['pairs']),GT=sum(len(g) for g in d['gt'][:u]),A=float(native[0]),B=float(native[1]))
    if len(d['pairs']):
     for a in ARMS:z[a]=float(score(d['ovs'][0],mix(d,a),k)-native[0])
    rows.append(z)
 write('data/mini_conditional.csv',rows)
if __name__=='__main__':compute()
