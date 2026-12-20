"""An equivalent matching pair sensitivity, conditional class AP, not native detector AP."""
from pair_ties import *
from official_bridge import reference,plug,api
from contextlib import redirect_stdout
from floating import fvalue
import sys,io
out=Path('data/bike')
def run(seg):
 assert seg in range(3);out.mkdir(exist_ok=True)
 d=load(2,'DINO','Bicycle','val',raw=True);alt,t=tie(d)
 assert t==dict(changed=1,lost=2,s_members=0,x_members=0)
 old=sorted(set(map(tuple,d['pairs']))-set(map(tuple,alt['pairs'])))
 new=sorted(set(map(tuple,alt['pairs']))-set(map(tuple,d['pairs'])))
 assert len(old)==len(new)==2
 i=old[0][0];a,b=old[0][3],old[1][3];links=[];obj=[]
 for design,pairs in [('frozen',old),('equal',new)]:
  costs=[]
  for j,sa,sb,xa,xb,s,x in pairs:
   assert i==j
   g,h=d['ann'][i].index(s),d['ann'][i].index(x)
   w,v=[u[i] for u in d['ovs']]
   da=abs(w[sa,g]-w[xa,h]);db=abs(v[sb,g]-v[xb,h]);gap=max(da,db)
   assert gap<=.10;costs.append(F(gap))
   links.append(dict(design=design,image=d['ids'][i],s_gt=s,x_gt=x,write=xa,donor=sb,gapA=da,gapB=db,cost=gap,scaled=int(gap*SCALE)))
  obj.append(sum(costs))
 assert obj[0]==obj[1]
 if seg==0:write(out/'edges.csv',links)
 H=read(hist(2,'DINO','val','Bicycle',20)/'XS'/'exact.csv')
 engine=Sparse(alt,20,'XS',16,3);base=truth(d,20)[0]
 with redirect_stdout(io.StringIO()):
  gt=reference(d);val,f0,p=api(d,gt,plug(d,'base',()),20)
 assert val==base and abs(f0-fvalue(p,d['stat']['gt']))<1e-9
 path=out/f'{seg}.csv';seen=read(path) if path.exists() else []
 done={int(x['z']) for x in seen}
 for z,s in enumerate(subs()):
  if z%3!=seg or z in done:continue
  check();start=time.perf_counter();r=plug(d,'XS',s)
  rec=dict(z=z,S=optstr(s),Y0=float(base),F0=f0)
  for label in ['old','new']:
   if label=='new':r[i,a],r[i,b]=int(r[i,b]),int(r[i,a])
   with redirect_stdout(io.StringIO()):value,sw,pp=api(d,gt,r,20)
   expected=F(H[z]['AP_R']) if label=='old' else engine.run(s)
   err=abs(sw-fvalue(pp,d['stat']['gt']))
   if value!=expected or err>=1e-9:
    Path('logs/quarantine_bike.log').write_text(str((label,z,value,expected,sw,err)));raise ArithmeticError(label)
   loc=ranks(r[i]*(-1))
   rec.update({label+'_R':str(value-base),label+'_gain':float(value-base),label+'_F':sw-f0,label+'_error':err,label+'_rank1':int(loc[a])+1,label+'_rank2':int(loc[b])+1,label+'_TP50':len(pp[0]),label+'_TP75':len(pp[5])})
  rec['seconds']=time.perf_counter()-start;seen.append(rec)
  if len(seen)%5==1:write(path,seen);print(seg,z,rec['old_gain'],rec['new_gain'],rec['seconds'],flush=True)
 write(path,seen)
def total():
 rows=sorted([r for seg in range(3) for r in read(out/f'{seg}.csv')],key=lambda r:int(r['z']))
 assert len(rows)==697 and all(int(t['z'])==j and t['S']==optstr(s) for j,(t,s) in enumerate(zip(rows,subs(),strict=True)))
 x=next(t for t in read('data/tie_effects.csv') if (t['panel'],t['arm'],t['K'])==('2_DINO_Bicycle_val','XS','20'))
 assert hashlib.sha256('|'.join(r['new_R'] for r in rows).encode()).hexdigest()==x['result_digest']
 stats=[]
 for tag in ['old','new']:
  g=[F(r[tag+'_R']) for r in rows];f=[float(r[tag+'_F']) for r in rows]
  stats.append(dict(design=tag,N=len(g),minR=float(min(g)),maxR=float(max(g)),minF=min(f),maxF=max(f),passR=sum(a>=F(1,4) for a in g),passF=sum(a>=.25 for a in f),maxerr=max(float(r[tag+'_error']) for r in rows),identical_R=len(g),wall_sum=sum(float(r['seconds']) for r in rows)))
 print(stats);write(out/'summary.csv',stats)
if __name__=='__main__':
 if sys.argv[1]=='total':total()
 else:run(int(sys.argv[1]))
