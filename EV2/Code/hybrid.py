"""Componentwise fixed-action / graph comparison. Prefixes are stored by event time."""
from ablation import mechanism as mech, parent
from recodit.certification import UNMATCHED
from recodit.scoring import TH
from unittest.mock import patch
import numpy as np
import joint_prefix
def capture(arm,v,k,b):
 # Record the parent's already computed fixed actions without modifying its result.
 actions=[]
 original=parent.fixed_actions
 def keep(*args):
  a=original(*args);actions.append(a);return a
 with patch.object(parent,'fixed_actions',keep):
  result=mech.parent_certificate(arm,v,k,b)
 assert len(actions)==10*len(v)
 return result,np.array(actions).reshape(10,-1)
def strengthen(args,base,acts):
 r,h,o,b,ov,c,p,e,l,n=args;q=r.shape[1]
 pieces=[];details={}
 for im,v in enumerate(ov):
  for block in joint_prefix.components(v,p[im]):
   u=im*q+np.array(block)
   # Unknown is distinct from a guaranteed FP. Conditional success alone cannot force admission.
   assured=(acts[:,u]>=0)&c.ravel()[u]
   possible=(acts[:,u]!=UNMATCHED)&p.ravel()[u]&(v[block].max(axis=1)[None,:]>=TH[:,None])
   action=(np.sort(np.where(assured,l[u],n+1),axis=1),np.sort(np.where(possible,e[u],n+1),axis=1))
   graph=mech.graph_events(v[block],u,c,e,l,n)
   # Event j occurs by k iff its jth sorted time is <=k. Min time implements max count.
   a,g=[np.clip(np.array(x),1,n+1) for x in (action,graph)]
   comb=np.stack((np.minimum(a[0],g[0]),np.maximum(a[1],g[1])))
   assert (comb[0]>=comb[1]).all()
   details[tuple(u)]=(a,g,comb)
   pieces.append(comb)
 return mech.intersect(base,mech.sum_events(pieces,n)),details
def check_local(details,ids,tp,n):
 # Full independent audit on small released fixtures.
 lookup=np.full(n+1,n+1,int)
 for u,curves in details.items():
  use=np.isin(ids,u)
  for j,line in enumerate(tp):
   pos=np.flatnonzero(use&line)+1
   times=np.pad(pos,(0,len(u)-len(pos)),constant_values=n+1)
   for bounds in curves:assert (bounds[0,j]>=times).all() and (bounds[1,j]<=times).all()
def check_batch(details,eligible,positions,n):
 # positions[z,t,slot] is a pooled TP position, n+1 for no TP.
 for u,curves in details.items():
  times=np.sort(positions[:,:,np.searchsorted(eligible,u)],axis=-1)
  lo,hi=times.min(0),times.max(0)
  for bounds in curves:
   assert (bounds[0]>=hi).all() and (bounds[1]<=lo).all()
def summarize_local(stats,details,n):
 # Compare at the component level before the global parent and joint product tests.
 out={}
 for im,block,stop,orders,paths in stats['tracks']:
  u=tuple(sorted(block));act,graph,both=details[u]
  full=np.clip(np.array(mech.collapse(paths) if not stop else mech.neutral(len(u),n)),1,n+1)
  out[u]=dict(action_graph_gain=int((graph[0]-both[0]+both[1]-graph[1]).sum()),
              full_lower_gain=int(np.maximum(both[0]-full[0],0).sum()),full_upper_gain=int(np.maximum(full[1]-both[1],0).sum()),
              hybrid_lower_gain=int(np.maximum(full[0]-both[0],0).sum()),hybrid_upper_gain=int(np.maximum(both[1]-full[1],0).sum()))
 return out
