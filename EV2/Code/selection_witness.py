from decisions import *
def main():
 wins=[];cases=[]
 for item in schedule.cells():
  f,cat,k,dom,tag=item
  if dom>697:continue
  key=dict(family=f,category=cat,K=k,domain=dom,panel=tag)
  p=Path('Certificates')/schedule.name(item)
  y0=F(read(p/'native.csv')[0]['AP_R'])
  scores={a:[F(v['AP_R']) for v in read(p/a/'exact.csv')] for a in ARMS}
  opts=catalogue(dom)
  native=[a for a in ARMS if scores[a][0]==max(scores[b][0] for b in ARMS)]
  for choice in native:
   loss=[]
   for z,s in enumerate(opts):
    delta={a:scores[a][z]-y0 for a in ARMS}
    winners=[a for a in ARMS if delta[a]==max(delta.values())]
    cost=max(delta.values())-delta[choice]
    loss.append(cost)
    if z==0 or cost>0:
     wins.append(dict(**key,anchor_arm=choice,z=z,batches='|'.join(map(str,s)),winners='|'.join(winners),regret_R=cost,regret=float(cost),**{a:float(v) for a,v in delta.items()}))
   cases.append(dict(**key,anchor_arm=choice,n_losses=sum(x>0 for x in loss),max_regret_R=max(loss),max_regret=float(max(loss)),z_worst=loss.index(max(loss)),anchor_gain=float(scores[choice][0]-y0),worst_gain=float(min(scores[choice])-y0)))
 save('TransferDecisions/fixed_best_witnesses.csv',wins)
 save('TransferDecisions/fixed_best_summary.csv',cases)
if __name__=='__main__':main()
