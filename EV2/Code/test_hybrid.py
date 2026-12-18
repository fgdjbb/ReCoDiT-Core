from data import *
import hybrid,independent
from fixtures import targeted
from ablation import mechanism
rows=[]
for name,(arm,v,k,b),policy in targeted():
 if name not in ['1-Greedy','2-Multiple','4-Truncation','5-Pooled','6-Joint','7-Tie','7-ReverseTie','8-Vertices']:continue
 (args,base,_,_),acts=hybrid.capture(arm,v,k,b)
 curve,parts=hybrid.strengthen(args,base,acts)
 direct=independent.Direct(v,k);lo,hi=mechanism.ap(curve,direct.g)
 cnt=0
 for z in independent.choices(len(arm[1]),b):
  val,ids,tp,actions=direct.run(arm,z);counts=tp.cumsum(1);cnt+=1
  hybrid.check_local(parts,ids,tp,len(ids))
  assert lo<=val<=hi and (curve[0]<=counts).all() and (curve[1]>=counts).all()
 rows.append(dict(fixture=name,choices=cnt,checks=cnt*counts.size,violations=0))
save('Pilot/hybrid_fixtures.csv',rows)
print(rows)
