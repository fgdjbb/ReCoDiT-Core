"""One-point control, reads only original predictions, no ReCoDiT imports."""
from inputs import *
def apR(tps,g):
 # Only TP positions can increase interpolated precision. Compute integer maxima.
 total=F(0)
 for pp in tps:
  n=0;den=1;grid=100
  for j in range(len(pp),0,-1):
   k=int(pp[j-1])
   if j*den>n*k:n,den=j,k
   grid=min(grid,100*j//g)
   below=100*(j-1)//g if j>1 else -1
   if grid>below:
    total+=F(n*(grid-below),den)
    grid=below
 return total*F(10,101)
def score(ov,r,k,detail=False):
 m,q=r.shape
 # Smaller is earlier. Stable local ordering explicitly precedes cap.
 local=np.argsort(r,axis=1,kind='stable')[:,:k]
 kept=(local+q*np.arange(m)[:,None]).ravel()
 order=kept[np.lexsort((kept,r.ravel()[kept]))]
 spot=np.empty(m*q,'i4');spot[order]=np.arange(1,len(order)+1)
 tp=[[] for _ in TH];G=sum(x.shape[1] for x in ov)
 for i,w in enumerate(ov):
  if not w.shape[1]:continue
  for j,threshold in enumerate(TH):
   taken=set()
   for a in local[i][np.max(w[local[i]],axis=1)>=threshold]:
    ok=[g for g,u in enumerate(w[a]) if g not in taken and u>=threshold]
    if ok:
     taken.add(max(ok,key=lambda g:(w[a,g],g)))
     tp[j].append(spot[i*q+a])
 for a in tp:a.sort()
 val=apR(tp,G)
 return (val,order,tp) if detail else val
def truth(d,k):
 z=d['meta'];v=z['ver'];cat=z['cat'];fam=z['fam'];panel=z['panel']
 if v==2:rows=read(hist(v,fam,panel,cat,k)/'native.csv')
 else:rows=[u for u in read(EV1/'EV1_NATIVE_AP.csv') if u['category']==cat and u['panel']==panel and int(u['K'])==k]
 return [F(u['AP_R']) for u in rows][::(-1 if z['reverse'] else 1)]
