"""All cumulative curves have axes (side, IoU, positive prefix)."""
from pathlib import Path
import os,sys,csv,resource
from time import perf_counter as clock
from fractions import Fraction as F
import numpy as np
from . import observed,parent
import joint_prefix
from recodit.scoring import hits,TH
from recodit.shared_batches import budget_max
from recodit.gt_graph import matching_events,cover_events
from recodit.exact_ap import events,ap_points,outward_c,rational_grid
from verify_events import effects as interval
from independent import effects,Direct,choices

if not __debug__:raise RuntimeError('checks required')
CHAIN=('M0','M1-Oracle','M2','M3')
METHODS=CHAIN+('M1-Fast','Fast-G','Multi-only')
def write(path,rows):
 rows=list(rows); assert rows
 with path.open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  wr.writeheader();wr.writerows(rows)
def parent_certificate(a,v,k,b):
 tic=clock();cap=[];tr=[]
 z,_=parent.stages(a,v,tuple(range(len(a[1]))),b,cap=k,trace=tr,mode='A6-LocalTopK',capture=cap)
 return cap[0],np.asarray(tr).transpose(1,0,2),z,clock()-tic
def ap(curve,g,contract='R'):
 pair=tuple(ap_points([(*events(x,g),g) for x in side],contract) for side in curve)
 return pair if contract=='R' else outward_c(*pair)
def grids(curve,g):
 return np.array([[rational_grid(*events(x,g),g) for x in side] for side in curve],object)
def intersect(parent,pair):
 z=np.stack((np.maximum(parent[0],pair[0]),np.minimum(parent[1],pair[1])))
 assert (z[0]<=z[1]).all()
 return z
def neutral(s,n):return np.full((10,s),n+1,int),np.ones((10,s),int)
def collapse(paths):
 return np.maximum.reduce([x[0] for x in paths]),np.minimum.reduce([x[1] for x in paths])
def sum_events(pairs,n):
 if not pairs:return np.zeros((2,10,n),int)
 return np.array([[np.bincount(np.minimum(row,n+1),minlength=n+2)[1:n+1].cumsum()
                  for row in np.concatenate([p[i] for p in pairs],axis=1)] for i in (0,1)])
def greedy_events(order,lab,c,early,late,n):
 certain=np.flatnonzero(c.ravel()[order])
 end=certain[-1]+1 if len(certain) else 0
 return (np.sort(np.where(lab & (np.arange(len(order))<end),late[order],n+1),axis=1),
         np.sort(np.where(lab,early[order],n+1),axis=1))
def shared(args,base,policy=None):
 stats={'policy':policy or {}}
 sep,full=observed.strengthen(*args,stats)
 return stats,intersect(base,sep),intersect(base,full)
def oracle(args,base,stats):
 # Only complete singleton covers can reach this greedy call.
 r,h,o,b,ov,c,p,e,l,n=args
 if stats['audit']['arm_stop']:return base.copy(),None,base.copy()
 parts=[];multi=[]
 for im,ids,stop,orders,paths in stats['tracks']:
  blank=neutral(len(ids),n)
  if not stop and len(paths)==1:
   u=np.array(orders[0][0]);lab=hits(ov[im][u%r.shape[1]],None).astype(bool)
   part=greedy_events(u,lab,c,e,l,n)
   assert all(np.array_equal(part[i],paths[0][i]) for i in (0,1))
   parts.append(part)
  else:parts.append(blank)
  multi.append(collapse(paths) if not stop and len(paths)>1 else blank)
 raw=sum_events(parts,n)
 return intersect(base,raw),raw,intersect(base,sum_events(multi,n))
def graph_events(v,u,c,e,l,n):
 # Existing occupancy cover and matching capacity applied only inside this block.
 out=tuple(np.full((10,len(u)),n+1,int) for _ in range(2))
 for j,t in enumerate(TH):
  edges=v>=t
  lo=cover_events(edges,c.ravel()[u],l[u])
  hi=matching_events(edges,np.ones(len(u),bool),e[u])
  for a,ev in zip(out,(lo,hi)):a[j,:len(ev)]=sorted(ev)
 return out
def adjacent(r,h,o,b,u):
 # The anchor is a legal empty edit. Same-source order is guaranteed by arm_check.
 i,j=u[:-1],u[1:]
 cross=o[i]!=o[j]
 if not np.any(cross):return True
 i,j=i[cross],j[cross]
 return bool(np.all(r[i]-r[j]+(i>j)+budget_max(h[i]-h[j],b)<=0))
def fast(args,base,graph=False):
 start=clock()
 r,h,o,b,ov,c,p,e,l,n=args;q=r.shape[1]
 rf=r.ravel();of=o.ravel();parts=[];proof={};test=greedy=leaf=0.
 for im,v in enumerate(ov):
  for block in joint_prefix.components(v,p[im]):
   tic=clock()
   ids=np.asarray(block)+im*q
   u=ids[np.lexsort((ids,rf[ids]))]
   ok=adjacent(rf,h,of,b,u)
   proof[tuple(u)]=ok
   test+=clock()-tic
   tic=clock()
   if ok:
    lab=hits(v[u%q],None).astype(bool)
    greedy+=clock()-tic;tic=clock()
    part=greedy_events(u,lab,c,e,l,n)
   elif graph:part=graph_events(v[u%q],u,c,e,l,n)
   else:part=neutral(len(u),n)
   parts.append(part);leaf+=clock()-tic
 fold=clock()
 z=intersect(base,sum_events(parts,n))
 end=clock()
 return z,proof,dict(classify_s=test,greedy_s=greedy,envelope_s=leaf+end-fold,
                     graph_misc_s=fold-start-test-greedy-leaf,increment_s=end-start)
def run(a,v,k,b,policy=None,check_original=False):
 args,base,z,seconds=parent_certificate(a,v,k,b)
 g=sum(x.shape[1] for x in v)
 stats,sep,full=shared(args,base,policy)
 one,raw,multi=oracle(args,base,stats)
 quick,proof,ft=fast(args,base)
 alt,proof2,gt=fast(args,base,True)
 assert proof==proof2
 curves=dict(zip(METHODS,(base,one,sep,full,quick,alt,multi)))
 aps={m:ap(x,g) for m,x in curves.items()}
 assert aps['M0']==z
 for old,new in list(zip(CHAIN,CHAIN[1:]))+[('M0','M1-Fast'),('M1-Fast','Fast-G'),('M0','Multi-only'),('Multi-only','M2')]:
  a0,a1=curves[old];b0,b1=curves[new]
  assert (a0<=b0).all() and (b1<=a1).all() and (b0<=b1).all(),(old,new)
  assert aps[old][0]<=aps[new][0]<=aps[new][1]<=aps[old][1]
 if check_original:
  st={'policy':policy or {}}
  s,f=joint_prefix.strengthen(*args,st)
  assert np.array_equal(intersect(base,s),sep) and np.array_equal(intersect(base,f),full)
 return dict(args=args,curves=curves,aps=aps,stats=stats,proof=proof,raw=raw,parent_s=seconds,fast=ft,graph=gt)
def truth(result,a,direct,b,deep=False,expected=None):
 r,h,o,b0,ov,c,p,e,l,n=result['args'];assert b==b0
 m,q=r.shape
 all_ids=np.ones(r.size,bool);any_ids=np.zeros(r.size,bool)
 scores=[];seen={};times=[];selected_lengths={};pooled={}
 # Taking the intersection verifies all methods at once for every realised count.
 lo=np.maximum.reduce([x[0] for x in result['curves'].values()])
 hi=np.minimum.reduce([x[1] for x in result['curves'].values()])
 for index,s in enumerate(choices(len(a[1]),b)):
  t=clock();value,ids,tp,actions=direct.run(a,s);times.append(clock()-t)
  scores.append(value)
  if expected is not None:assert str(value)==expected[index]
  mask=np.zeros(r.size,bool);mask[ids]=True
  all_ids&=mask;any_ids|=mask
  pos=np.arange(1,n+1)
  assert (e[ids]<=pos).all() and (pos<=l[ids]).all()
  curve=tp.cumsum(1)
  assert (lo<=curve).all() and (curve<=hi).all()
  for low,high in result['aps'].values():assert low<=value<=high
  if deep:
   order=r.ravel().copy()
   for j in s:order+=h[:,j]
   lookup={i:j for j,i in enumerate(ids)}
   for im,block,stop,orders,paths in result['stats']['tracks']:
    ix=tuple(block);w=tuple(sorted(ix,key=lambda i:(order[i],i)))
    seen.setdefault(ix,set()).add(w)
    if not stop:assert w in [x[0] for x in orders]
    kept=[i for i in w if mask[i]]
    assert tuple(kept)==w[:len(kept)]
    selected_lengths.setdefault(ix,set()).add(len(kept))
    for i in kept:pooled.setdefault(i,set()).add(lookup[i])
    label=hits(ov[im][np.array(w)%q],None)
    assert np.array_equal(label[:,:len(kept)],tp[:,[lookup[i] for i in kept]])
 assert np.array_equal(c.ravel(),all_ids) and np.array_equal(p.ravel(),any_ids)
 if deep:
  for ids,unique in result['proof'].items():
   if ids in seen:assert unique==(len(seen[ids])==1)
 return scores,dict(choices=len(scores),prefix_checks=len(scores)*10*n,member_checks=len(scores)*r.size,
                    position_checks=len(scores)*n,Direct_s=sum(times),violations=0),seen,selected_lengths,pooled
