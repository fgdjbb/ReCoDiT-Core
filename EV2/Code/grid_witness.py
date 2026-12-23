from decisions import *
def main():
 out=[];comp=[]
 for job in schedule.cells():
  fam,cat,k,dom,panel=job
  if not schedule.done(job) or dom>697:continue
  base=Path('Certificates')/schedule.name(job)
  y0=F(read(base/'native.csv')[0]['AP_R']);opts=catalogue(dom)
  for a in ARMS:
   rows=read(base/a/'exact.csv');v=[F(r['AP_R']) for r in rows]
   anchor,lo,hi=v[0]-y0,min(v)-y0,max(v)-y0
   bounds={r['method']:(F(r['L'])-y0,F(r['U'])-y0) for r in read(base/a/'endpoints.csv')}
   obs={m:(min(v[i] for i in ix)-y0,max(v[i] for i in ix)-y0) for m,ix in sampled(opts).items()}
   for j in range(41):
    d=F(j,20);truth=decide((lo,hi),d)
    cert={m:decide(b,d) for m,b in bounds.items()}
    observed={m:decide(b,d) for m,b in obs.items()}
    if not (truth==H or len(set(cert.values())|{truth})>1):continue
    zlo,zhi=v.index(lo+y0),v.index(hi+y0)
    z=zhi if observed['Fixed']==R else zlo
    detail=dict(family=fam,panel=panel,category=cat,K=k,domain=dom,arm=a,delta=float(d),analysis='primary' if j in FOCUS else 'extension',anchor=float(anchor),minimum=float(lo),maximum=float(hi),zmin=zlo,zmax=zhi,oracle='Reference-dependent' if truth==H else truth,**cert,**observed)
    if truth==H:
     out.append(dict(**detail,anchor_R=anchor,counterexample_R=v[z]-y0,counterexample_z=z,batches=rows[z]['batches']))
    else:
     comp.append(dict(**detail,**{m+tag:float(bounds[m][i]) for m in ['Exact-local','Hybrid','Full','Combined'] for i,tag in enumerate(['_L','_U'])}))
 save('EV2_FIXED_REFERENCE_FAILURES.csv',out)
 save('TransferDecisions/differing_certificates.csv',comp)
if __name__=='__main__':main()
