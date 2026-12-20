"""Sensitivity to exactly co-optimal links in the second assignment."""
from association import *
from sparse import Sparse
from decide import *
def tie(d):
 diff=Counter();packed=[];cut=d['stat']['cut'];stable=[]
 for i,g in enumerate(d['gt']):
  if not len(g):continue
  n=len(g);links=[];rk=[]
  for ov,sc in zip(d['ovs'],d['sc']):
   w=ov[i].T;u,v=lsa(np.where(w>=.50,(n+1)+w,0.),maximize=True)
   links.append({int(j):int(z) for j,z in zip(u,v) if w[j,z]>=.5});rk.append(ranks(sc[i]))
  a,b=links;left=[];right=[]
  for j in sorted(set(a)&set(b)):
   v=abs(rk[0][a[j]]-rk[1][b[j]])/(len(rk[0])-1)
   (left if v<=cut else right).append(j)
  if not left or not right:continue
  def gap(j,z):return max(abs(ov[i][c[j],j]-ov[i][c[z],z]) for ov,c in zip(d['ovs'],links))
  C=np.asarray([[gap(j,z) for z in right] for j in left])
  u,v=lsa(np.where(C<=.10,C,len(left)+len(right)+1))
  ref={int(j):int(z) for j,z in zip(u,v) if C[j,z]<=.10}
  edge={(int(j),int(z)):-int(C[j,z]*SCALE) for j,z in zip(*np.nonzero(C<=.10))}
  alt=alternate(len(left),edge,ref)
  assert obj(edge,ref)==obj(edge,alt)
  if alt!=ref:
   diff['changed']+=1;diff['lost']+=len(set(ref.items())-set(alt.items()))
   diff['s_members']+=len(set(ref)-set(alt));diff['x_members']+=len(set(ref.values())-set(alt.values()))
  for assignment,lst in [(alt,packed),(ref,stable)]:
   for j,z in sorted(assignment.items()):
    s,x=left[j],right[z];ann=d['ann'][i];lst.append((i,a[s],b[s],a[x],b[x],ann[s],ann[x]))
 assert stable==list(map(tuple,d['pairs']))
 return dict(d,pairs=np.asarray(packed,dtype='i8').reshape(-1,7)),{k:diff[k] for k in 'changed lost s_members x_members'.split()}
def classify(v,m):return 'A' if passes(min(v),m) else 'R' if not passes(max(v),m) else 'M'
def winners(V):
 return [tuple(j for j,y in enumerate(a) if y==max(a)) for a in zip(*V)]
def run(key):
 v,f,c,p=key.split('_');v=int(v);start=time.perf_counter();d=load(v,f,c,p);alt,diff=tie(d)
 old=next(a for a in read('data/assignment.csv') if a['key']==key);assert int(old['pair_ties'])==diff['changed']
 rec=[];S=list(subs());q=d['sc'][0].shape[1];info=[]
 for k in [100,20]:
  orig=[];new=[];base=truth(d,k)[0];assert base==score(d['ovs'][0],-d['sc'][0],k)
  for arm in ARMS:
   check()
   def writes(o):return set(zip(*index_pair(o['pairs'],q,arm)))
   nw=len(writes(d)-writes(alt));a=[F(t['AP_R'])-base for t in read(hist(v,f,p,c,k)/arm/'exact.csv')]
   if nw:
    e=Sparse(alt,k,arm,16,3);b=[e.run(s)-base for s in S]
    for j in {0,b.index(min(b)),b.index(max(b))}:
     assert score(alt['ovs'][0],mix(alt,arm,S[j]),k)-base==b[j]
   else:b=a
   orig.append(a);new.append(b);gap=[abs(x-y) for x,y in zip(a,b)]
   rec.append(dict(panel=key,K=k,arm=arm,pairs=len(d['pairs']),**diff,changed_writes=nw,N=len(b),old0=float(a[0]),new0=float(b[0]),oldmin=float(min(a)),oldmax=float(max(a)),newmin=float(min(b)),newmax=float(max(b)),minz=b.index(min(b)),maxz=b.index(max(b)),max_abs_change=float(max(gap)),argmax=gap.index(max(gap)),changed_values=sum(x!=y for x,y in zip(a,b)),sign_reversed=sum(x*y<0 for x,y in zip(a,b)),old=''.join(classify(a,F(t,20)) for t in focus),new=''.join(classify(b,F(t,20)) for t in focus),fine_changed=sum(classify(a,F(t,20))!=classify(b,F(t,20)) for t in range(41)),result_digest=hashlib.sha256('|'.join(map(str,b)).encode()).hexdigest()))
  for stay in [0,1]:
   add=[[F(0)]*697] if stay else [];u,z=winners(add+orig),winners(add+new)
   info.append(dict(panel=key,K=k,Y0=stay,empty_diff=int(u[0]!=z[0]),set_changed=sum(x!=y for x,y in zip(u,z)),disjoint=sum(not set(x)&set(y) for x,y in zip(u,z)),seconds=time.perf_counter()-start))
 print(key,diff,round(time.perf_counter()-start,2),flush=True);return rec,info
if __name__=='__main__':
 x=[];y=[]
 for r in read('data/assignment.csv'):
  if r['key'].endswith('_dev'):continue
  a,b=run(r['key']);x+=a;y+=b;write('data/tie_effects.csv',x);write('data/tie_picks.csv',y)
