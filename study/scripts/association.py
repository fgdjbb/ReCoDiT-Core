"""Integer assignment audit of the two separate bipartite optimizations, no raw exports."""
from inputs import *
SCALE=2**53
def hungarian(cost):
 # One augmenting alternating path per row, exact Python integer potentials.
 n=len(cost);m=len(cost[0]);assert n<=m
 u=[0]*(n+1);v=[0]*(m+1);owner=[0]*(m+1);back=[0]*(m+1)
 for i in range(1,n+1):
  owner[0]=i;seen=set();cur=0;dist=[10**40]*(m+1)
  while owner[cur]:
   seen.add(cur);a=owner[cur];t=cost[a-1];least=10**40
   for h in range(1,m+1):
    if h in seen:continue
    w=t[h-1]-u[a]-v[h]
    if w<dist[h]:dist[h]=w;back[h]=cur
    if least>dist[h]:least=dist[h];nxt=h
   for h in range(m+1):
    if h in seen:u[owner[h]]+=least;v[h]-=least
    else:dist[h]-=least
   cur=nxt
  while cur:
   old=back[cur];owner[cur]=owner[old];cur=old
 ans={a-1:h-1 for h,a in enumerate(owner) if a and h}
 assert len(ans)==n and sum(cost[i][j] for i,j in ans.items())==sum(u[1:])+sum(v[1:])
 assert all(v[j]<=0 for j in range(1,m+1)) and all(u[i+1]+v[j+1]<=w for i,row in enumerate(cost) for j,w in enumerate(row))
 return ans
def alternate(n,edge,ref):
 # weight per valid edge = cardinality bonus + signed IoU (or negative gap)
 if not edge:return {}
 ids=sorted(set(j for i,j in edge));pos={x:j for j,x in enumerate(ids)}
 cost=[[10**30]*(len(ids)+n) for _ in range(n)]
 for i in range(n):cost[i][len(ids)+i]=0
 for (a,b),w in edge.items():
  assert abs(w)<=SCALE
  cost[a][pos[b]]=-((2*n+1)*SCALE+w)*(n+1)+int(ref.get(a)==b)
 return {a:ids[b] for a,b in hungarian(cost).items() if b<len(ids)}
def obj(e,m):return len(m),sum(e[z] for z in m.items())
def toy():
 import random
 rng=random.Random(20261220);N=0
 for n in range(1,6):
  for m in range(1,6):
   for rep in range(16):
    e={(i,j):rng.randint(-4,5) for i in range(n) for j in range(m) if rng.random()<.63}
    choices=[]
    for a in itertools.product(range(-1,m),repeat=n):
     x={i:j for i,j in enumerate(a) if j!=-1}
     if len(set(x.values()))!=len(x) or not all(b in e for b in x.items()):continue
     choices.append((obj(e,x),x))
    best=max(k for k,x in choices);opts=[x for k,x in choices if k==best];ref=opts[0]
    alt=alternate(n,e,ref);assert alt in opts and ((alt==ref)==(len(opts)==1));N+=1
 return N
def one(ver,fam,cat,panel):
 d=load(ver,fam,cat,panel);stat=d['stat'];cut=stat['cut'];key=f'{ver}_{fam}_{cat}_{panel}';ct=Counter();fail=[];ties=[];packed=[];t=time.perf_counter()
 def checkopt(n,edge,ref,i,phase):
  alt=alternate(n,edge,ref);x=obj(edge,ref);y=obj(edge,alt)
  ct[phase+'_solves']+=1;ct[phase+'_edges']+=len(edge)
  if y!=x:fail.append(dict(panel=key,i=i,phase=phase,n=n,count=x[0],alt_count=y[0],unit_diff=y[1]-x[1]))
  if alt!=ref:
   changed=set(alt.items())^set(ref.items());ct[phase+'_ties']+=int(x==y)
   ties.append(dict(panel=key,i=i,phase=phase,edges=len(edge),changed=len(changed),same_cost=int(x==y)))
  return set(j for j in set(alt)|set(ref) if alt.get(j)!=ref.get(j))
 for i,g in enumerate(d['gt']):
  if not len(g):continue
  if i%200==0:check()
  n=len(g);links=[];diff=[];rk=[]
  for key2,ov,sc in zip(['A','B'],d['ovs'],d['sc']):
   w=ov[i].T;u,v=lsa(np.where(w>=.50,w+(n+1),0.),maximize=True)
   ref={int(j):int(z) for j,z in zip(u,v) if w[j,z]>=.5}
   edge={(int(j),int(z)):int(w[j,z]*SCALE) for j,z in zip(*np.nonzero(w>=.50))}
   diff.append(checkopt(n,edge,ref,i,key2));links.append(ref)
   rk.append({j:p for p,j in enumerate(sorted(range(len(sc[i])),key=lambda j:(-sc[i,j],j)))})
  a,b=links;left=[];right=[]
  for j in sorted(set(a)&set(b)):
   v=abs(rk[0][a[j]]-rk[1][b[j]])/(len(rk[0])-1)
   (left if v<=cut else right).append(j)
  if not left or not right:continue
  def gap(j,z):return max(abs(ov[i][map1[j],j]-ov[i][map1[z],z]) for ov,map1 in zip(d['ovs'],links))
  C=np.asarray([[gap(j,z) for z in right] for j in left])
  u,v=lsa(np.where(C<=.10,C,len(left)+len(right)+1))
  ref={int(j):int(z) for j,z in zip(u,v) if C[j,z]<=.10}
  edge={(int(j),int(z)):-int(C[j,z]*SCALE) for j,z in zip(*np.nonzero(C<=.10))}
  alt=checkopt(len(left),edge,ref,i,'pair')
  for j,z in ref.items():
   s,x=left[j],right[z];ann=d['ann'][i]
   ct['touch']+=int(any(s in r or x in r for r in diff) or j in alt)
   packed.append((i,a[s],b[s],a[x],b[x],ann[s],ann[x]))
 assert packed==list(map(tuple,d['pairs']))
 if fail:
  write('logs/quarantine_assignment.csv',fail);raise ArithmeticError(key)
 ct['pairs']=len(packed);ct['gt']=stat['gt']
 cols='gt pairs A_solves B_solves pair_solves A_edges B_edges pair_edges A_ties B_ties pair_ties touch'.split()
 return dict(key=key,**{k:ct[k] for k in cols},objective_failures=len(fail),seconds=time.perf_counter()-t),ties
if __name__=='__main__':
 print('toy',toy(),flush=True);rows=[];ties=[]
 import sys
 for ver,fam,tasks,panels in ([(2,'DINO',list(IDS),['dev','val']),(2,'RT',list(IDS),['dev','val']),(1,'DINO',list(IDS)[:3],['dev','natural','challenge'])] if '--all-history' in sys.argv else [(2,'DINO',['Bicycle'],['val'])]):
  for cat,panel in itertools.product(tasks,panels):
   check();r,t=one(ver,fam,cat,panel);rows.append(r);ties.extend(t)
   print(r,flush=True);write('data/assignment.csv',rows)
   if ties:write('data/assignment_ties.csv',ties)
