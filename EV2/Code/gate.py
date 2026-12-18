from direct import *
from fixtures import targeted
checks=[]
for label,(a,v,k,b),_ in targeted():
 rep=Replay(a,v,k);cnt=0
 for s in independent.choices(len(a[1]),b):
  out=rep.run(s);compare(rep,s,out);cnt+=1
 checks.append(dict(case=label,count=cnt,passed=True))
save('Pilot/replay_parity.csv',checks)
