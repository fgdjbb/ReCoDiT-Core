"""All labels, counterexamples, dominance and margin comparisons use fractions."""
from experiment import *
import schedule
from verify_events import effects as response
from itertools import permutations
from collections import defaultdict
FOCUS=(0,5,10,20)
A,R,H='Accept','Reject','Abstain'
def passes(x,d):return x>=d if d else x>0
def decide(pair,d):
 l,u=pair;assert l<=u
 return A if passes(l,d) else R if not passes(u,d) else H
def sign(pair):return int(pair[0]>0)-int(pair[1]<0)
def sampled(opts):
 order=[0]+sorted(range(1,len(opts)),key=lambda i:hashlib.sha256(('EV2/sample/'+'|'.join(map(str,opts[i]))).encode()).digest())
 return {'Fixed' if n==1 else f'Sample-{n}':order[:n] for n in [1,5,10,20]}
def cost(row):
 d={k:float(v) for k,v in row.items()}
 p=d['parent_s'];g=d['fast_increment_s'];f=d['full_increment_s'];h=d['hybrid_increment_s'];i=d['intersection_s']
 return dict(zip(METHOD,[d['GT-prefix_s'],d['Graph_s'],p,p+h,p+g,p+f,p+g+f+i,p+g+f+i+h+d['combined_s']]))
def interval(a):return min(a),max(a)
def safety(ok,reason):
 if not ok:
  Path('Runtime/STOP').write_text('Decision inconsistency '+str(reason));raise ArithmeticError(reason)
def analyze(job):
 fam,cat,k,domain,panel=job
 base=Path('Certificates')/schedule.name(job)
 key=dict(family=fam,panel=panel,category=cat,K=k,domain=domain)
 opts=catalogue(domain);full=len(opts)==domain;samp=sampled(opts)
 data=defaultdict(list)
 y0,donor=[F(row['AP_R']) for row in read(base/'native.csv')]
 key.update(choices=len(opts),enumerated=int(full))
 vals={};bounds={m:{} for m in METHOD};costs={};times={};rss={}
 for a in ARMS:
  path=base/a
  for p,h in json.loads((path/'complete.json').read_text()).items():assert sha(path/p)==h
  records=read(path/'exact.csv')
  assert len(records)==len(opts) and all(int(r['z'])==i and r['batches']=='|'.join(map(str,opts[i])) for i,r in enumerate(records))
  vals[a]=[F(z['AP_R']) for z in records]
  for row in read(path/'endpoints.csv'):
   bounds[row['method']][a]=(F(row['L']),F(row['U']))
  row=read(path/'time.csv')[0];costs[a]=cost(row);rss[a]=int(row['peak_rss_kib'])
  times[a]=[float(v['direct_s']) for v in records]
  for name,idx in samp.items():costs[a][name]=float(row['direct_setup_s'])+sum(times[a][z] for z in idx)
  for m in ['Oracle-arm','Enumeration']:costs[a][m]=float(row['direct_setup_s'])+sum(times[a])
  data['admission'].append({**key,'arm':a,**read(path/'summary.csv')[0]})
  for src,dst in [('witness','members'),('orders','orders'),('joint','joint')]:
   f=path/(src+'.csv')
   if f.exists():
    for w in read(f):data[dst].append(dict(**key,arm=a,**w))
  for rec in records:
   z=int(rec['z']);data['replay'].append(dict(**key,arm=a,**rec,delta=float(vals[a][z]-y0)))
 for z in range(len(opts)):
  rec=independent.effects([vals[a][z] for a in ARMS])
  assert rec['E']==vals['SX'][z]-vals['XS'][z]
  for m in ('D','E','CZ','CM'):vals.setdefault(m,[]).append(rec[m])
 for m in METHOD:bounds[m].update(response([bounds[m][a] for a in ARMS]))
 def width(m,a):
  l,u=bounds[m][a];return u-l
 if full:
  bounds['Oracle-arm']={a:interval(vals[a]) for a in ARMS}
  bounds['Oracle-arm'].update(response([bounds['Oracle-arm'][a] for a in ARMS]))
  bounds['Enumeration']={a:interval(v) for a,v in vals.items()}
 for m,bd in bounds.items():
  for a,(l,u) in bd.items():
   ex,ey=interval(vals[a]);w=u-l
   safety(l<=ex<=ey<=u,(job,m,a))
   wx=width('Exact-local',a);wh=width('Hybrid',a)
   rec=dict(**key,quantity=a,method=m,Y0=float(y0),donor=float(donor),L_R=l,U_R=u,L=float(l),U=float(u),width=float(w),direction=sign((l,u)),guaranteed_margin=float(max(l,-u,0)),gain_local=float(wx-w),relative_gain_local=float((wx-w)/wx) if wx else '',gain_hybrid=float(wh-w),observed_lo=float(ex),observed_hi=float(ey))
   if full:
    wa=width('Oracle-arm',a)
    rec.update(exact_L=float(ex),exact_U=float(ey),arg_min=vals[a].index(ex),arg_max=vals[a].index(ey),slack=float(w-ey+ex),arm_slack=float(w-wa) if m!='Enumeration' else 0,coupling_slack=float(wa-ey+ex) if m!='Enumeration' else 0)
   data['cert'].append(rec)
 for m,idx in samp.items():bounds[m]={a:interval([vals[a][i] for i in idx]) for a in ARMS}
 for a in ARMS:
  delta=[x-y0 for x in vals[a]];ex=interval(delta)
  for t in range(41):
   d=F(t,20);truth=decide(ex,d) if full else ''
   oracle='Reference-dependent' if truth==H else 'Universal '+truth if truth else ''
   for m,bds in bounds.items():
    pair=tuple(s-y0 for s in bds[a]);claim=decide(pair,d)
    fail=bool(full and claim!=H and claim!=truth)
    if m not in samp:safety(not fail,(job,a,d,m))
    idx=samp.get(m)
    row=dict(**key,arm=a,method=m,delta=float(d),Y0=float(y0),lower=float(pair[0]),upper=float(pair[1]),decision=claim,oracle=oracle,unsupported=int(fail) if full else '',counterexample_z='',bound_abstention=int(claim==H and truth!=H) if full else '',n_sample=len(idx) if idx else len(opts) if m in ['Oracle-arm','Enumeration'] else '',compute_s=costs[a][m],whole_arm_rss_kib=rss[a],guarantee='finite observations' if idx else 'complete enumeration' if m in ['Oracle-arm','Enumeration'] else 'all choices')
    if fail:
     z=next(i for i,s in enumerate(delta) if passes(s,d)!=(claim==A))
     assert z not in idx
     row['counterexample_z']=z
     if m=='Fixed' and t in FOCUS:data['fail'].append(dict(**row,anchor_R=delta[0],counterexample_R=delta[z],batches='|'.join(map(str,opts[z])),anchor=float(delta[0]),counterexample=float(delta[z])))
    if t in FOCUS:data['decision'].append(row)
    data['grid'].append((m,t,claim,fail,truth))
 for m,bds in bounds.items():
  for a in ARMS:
   robust=True
   for b in ARMS:
    if a==b:continue
    exact=[x-y for x,y in zip(vals[a],vals[b])]
    l,u=interval([exact[i] for i in samp[m]]) if m in samp else interval(exact) if m=='Enumeration' else (bds[a][0]-bds[b][1],bds[a][1]-bds[b][0])
    if m not in samp:safety(l<=min(exact)<=max(exact)<=u,(job,m,a,b))
    robust &= l>=0
    data['pairwise'].append(dict(**key,method=m,a=a,b=b,L=float(l),U=float(u),weak_dominance=int(l>=0),actual_min=float(min(exact)) if full else ''))
   true=all(all(x>=y for x,y in zip(vals[a],vals[b])) for b in ARMS) if full else None
   data['selection'].append(dict(**key,method=m,arm=a,weak_best=int(robust),exact_best=int(true) if full else '',improvement_L=float(bds[a][0]-y0),**{f'best_and_accept_{t}':int(robust and passes(bds[a][0]-y0,F(t,20))) for t in FOCUS}))
 return key,data
def main():
 tables=defaultdict(list);grid=defaultdict(Counter);ledger_out=Path('EV2_EXACT_REPLAY_LEDGER.csv.tmp')
 with ledger_out.open('w') as f:
  wr=None
  for job in schedule.cells():
   if not schedule.done(job) or (Path('Certificates')/schedule.name(job)/'unavailable').exists():continue
   key,d=analyze(job)
   print(schedule.name(job),len(d['replay']),flush=True)
   if not wr:wr=csv.DictWriter(f,fieldnames=d['replay'][0].keys());wr.writeheader()
   wr.writerows(d.pop('replay'))
   for m,t,claim,fail,truth in d.pop('grid'):
    target=grid[tuple(key[i] for i in ('family','panel','K','domain'))+(m,t)]
    target[claim]+=1;target['fails']+=fail;target['oracle']+=truth in (A,R)
    if fail:target['wrong_'+claim]+=1
   for dst,rows in d.items():tables[dst].extend(rows)
 if not wr:raise RuntimeError('no completed cells')
 ledger_out.replace('EV2_EXACT_REPLAY_LEDGER.csv')
 for (fam,panel,k,dom,m,t),v in grid.items():
  n=v[A]+v[R]+v[H]
  assert v['wrong_'+A]+v['wrong_'+R]==v['fails']
  tables['margins'].append(dict(family=fam,panel=panel,K=k,domain=dom,method=m,delta=t/20,n=n,accept=v[A],reject=v[R],abstain=v[H],unsupported=v['fails'] if dom<=697 else '',wrong_accept=v['wrong_'+A] if dom<=697 else '',wrong_reject=v['wrong_'+R] if dom<=697 else '',coverage=(n-v[H])/n,reliable_coverage=(n-v[H]-v['fails'])/n if dom<=697 else '',gap_to_oracle=(v['oracle']-n+v[H]+v['fails'])/n if dom<=697 else ''))
 for key,f in dict(admission='ADMISSION_UNCERTAINTY',members='MEMBER_WITNESSES',orders='ORDER_WITNESSES',joint='JOINT_COMPETITION_WITNESSES',decision='TRANSFER_DECISION_RESULTS',fail='FIXED_REFERENCE_FAILURES',cert='CERTIFICATE_RESULTS',margins='MARGIN_COVERAGE',pairwise='PAIRWISE',selection='SELECTION').items():
  target='EV2_'+f+'.csv'
  if tables[key]:save(target,tables[key])
  else:Path(target).write_text('family,panel,category,K,domain,arm,image,component,z1,z2\n' if key=='joint' else 'family,panel,category,K,domain,arm,delta,decision,counterexample_z\n')
if __name__=='__main__':main()
