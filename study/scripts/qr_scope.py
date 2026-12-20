"""Exploratory support ablations and direct software denominator. No arrays exported."""
from qr_repeat import *
def probe(offset):
 key='qr' if offset==0 else 'qr_next';z=Path('data')/key
 dst=Path('data')/(key+'_scope');dst.mkdir(exist_ok=True)
 qr.outdir=dst
 files,keep=qr.forward(offset=offset)
 assert [x['sha256'] for x in read(dst/'native.csv')]==[x['sha256'] for x in read(z/'native.csv')]
 results=[];rows=read(z/'arms.csv')
 for cat in IDS:
  check()
  dev=sliced(files,keep,cat,'dev')
  d=sliced(files,keep,cat,'val',dev['stat']['cut']);d['boxes']=d['bb']
  both=np.zeros(d['sc'][0].shape,bool)
  assert np.array_equal(d['bb'][0],d['bb'][1])
  for i,w in enumerate(d['ovs'][0]):
   g=w.shape[1]
   if not g:continue
   u,v=lsa(np.where(w.T>=.50,(g+1)+w.T,0.),maximize=True)
   both[i,v[w[v,u]>=.50]]=True
  assert both.sum()==d['stat']['eligible']
  t=d['pairs'];s=np.zeros_like(both);x=np.zeros_like(s)
  s[t[:,0],t[:,1]]=True;x[t[:,0],t[:,3]]=True
  assert not (s&x).any() and (both&(s|x)).sum()==2*len(t)
  choices={'linked':both,'other':~both,'all':np.ones_like(both)}
  if len(t):choices.update(SS=s,XX=x,union=s|x)
  for K in [100,20]:
   plans=[]
   for kind in ('raw','ordinal','dev_only'):
    v=[]
    for i,a in enumerate(d['sc']):
     if kind=='raw':v.append(-a)
     elif kind=='ordinal':v.append(np.argsort(np.argsort(-a.ravel(),kind='stable')).reshape(a.shape))
     else:v.append(np.searchsorted(np.sort(-dev['sc'][i].ravel()),-a))
    def ev(r):return score(d['ovs'][0],r,K,True)
    b,o,pp=ev(v[0]);sw=fvalue(pp,d['stat']['gt'])
    if kind=='raw':
     y0=b
     if K==100 and cat=='Car':
      with contextlib.redirect_stdout(io.StringIO()):base,api0,_=api(d,reference(d),plug(d,'base',()),K)
      assert base==y0 and abs(api0-sw)<1e-10
      pairs=read(Path('data/qr_repeat' if not offset else z)/'same_box.csv')
      gain=np.asarray([float(r['official'])-api0 for r in pairs])
      gainR=np.asarray([float(r['car_gain']) for r in pairs])
      assert len(gainR)==697
      write(dst/'change.csv',[dict(m=m,R0=float(y0),F0=api0,Rlow=min(gainR),Rhigh=max(gainR),Flow=min(gain),Fhigh=max(gain),Fempty=gain[0],R_pass=(gainR>=m).sum() if m else (gainR>m).sum(),F_pass=(gain>=m).sum() if m else (gain>m).sum(),changed=((gain>=m)!=(gainR>=m)).sum() if m else ((gain>m)!=(gainR>m)).sum(),maxdiff=np.max(np.abs(gain-gainR))) for m in [0,.25,.50,1]])
    if kind=='ordinal':assert b==y0
    for name,cond in choices.items():
     r=np.where(cond,v[1],v[0]);y,order,tp=ev(r)
     plans.append(dict(key=key,cat=cat,K=K,scheme=kind,subset=name,written=cond.sum(),gt=d['stat']['gt'],devN=dev['sc'][0].size,N=r.size,baseline=float(b),gain=float(y-b),gain_F=fvalue(tp,d['stat']['gt'])-sw,dropped=len(set(o)-set(order)),tp50=len(tp[0])-len(pp[0])))
     if name in ['SS','XX'] and kind!='dev_only':
      old=next(a for a in rows if a['cat']==cat and int(a['K'])==K and a['arm']==name)
      assert float(y-b)==float(old['raw' if kind=='raw' else 'empty'])
   assert [p['gain'] for p in plans if p['subset']=='all'][0]==[p['gain'] for p in plans if p['subset']=='all'][1]
   results+=plans
  print(cat,len(results),flush=True)
 write(dst/'scope.csv',results)
if __name__=='__main__':probe(int(sys.argv[1]))
