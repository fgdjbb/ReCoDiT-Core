from cache import *
def main():
 src=read('data/mini_conditional.csv');out=[]
 for fam in MODELS:
  for c in IDS:
   check();d=load(2,fam,c,'val')
   srcsub=[r for r in src if r['fam']==fam and r['cat']==c]
   n=int(srcsub[0]['N']);d['sc']=[v[:n] for v in d['sc']];d['ovs']=[v[:n] for v in d['ovs']]
   d['pairs']=d['pairs'][d['pairs'][:,0]<n];d['stat']['gt']=int(srcsub[0]['GT'])
   if not len(d['pairs']):continue
   for row in srcsub:
    k=int(row['K']);y0=score(d['ovs'][0],-d['sc'][0],k)
    assert float(y0)==float(row['A'])
    for a in ARMS:
     check();e=Simple(d,k,a)
     vals=[e.run(s)-y0 for s in subs()]
     assert float(vals[0])==float(row[a])
     out.append(dict(fam=fam,cat=c,K=k,N=n,GT=d['stat']['gt'],pairs=len(d['pairs']),arm=a,empty=float(vals[0]),lo=float(min(vals)),hi=float(max(vals)),zmin=vals.index(min(vals)),zmax=vals.index(max(vals)),both_sign=int(min(vals)<0<max(vals))))
   print(fam,c,len(out),flush=True);write('data/mini_all.csv',out)
if __name__=='__main__':main()
