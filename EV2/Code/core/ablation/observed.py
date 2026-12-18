"""Bounded search. Returned counts must be intersected with the exact-local parent."""
from time import perf_counter as clock
import numpy as np
from recodit.scoring import hits

def components(v,possible):
    edges=(v>=.5)&possible[:,None]
    unseen=set(np.flatnonzero(edges.any(1)))
    while unseen:
        ids={min(unseen)}
        while True:
            gt=edges[list(ids)].any(0)
            bigger=set(np.flatnonzero(edges[:,gt].any(1)))
            if ids==bigger:break
            ids=bigger
        unseen-=ids
        yield sorted(ids)

def discard_reason(paths,limit):
    if not paths:return 'empty'
    if len(paths)>limit:return 'paths'
    return ''

def strengthen(rank,shifts,origin,budget,overlaps,c,p,early,late,n,stats,limit=64):
    """Time checks are cooperative. An interrupted arm returns neutral bounds."""
    start=clock()
    policy=dict(nodes=100000,global_nodes=2000000,products=100000,paths=limit,
                group=limit,seconds=None)
    if set(stats.get('policy',{}))-set(policy):raise ValueError('unknown search control')
    policy.update(stats.get('policy',{}))
    for key,v in policy.items():
        if v is None and key in ('nodes','global_nodes','products','seconds'):continue
        if (type(v) is not int and not (key=='seconds' and type(v) is float and np.isfinite(v))) or v<0:
            raise ValueError(key)
    deadline=start+policy['seconds'] if policy['seconds'] is not None else float('inf')
    def time_check():
        if clock()>=deadline:raise TimeoutError('time')
    m,q=rank.shape
    rank=rank.ravel().astype(np.int64);src=origin.ravel()
    shifts=shifts.astype(np.int64,copy=False)
    def impossible(x):
        return int(x[0])+sum(sorted(min(0,int(t)) for t in x[1:])[:budget])>0
    def comparison(i,j):
        return np.r_[rank[i]-rank[j]+int(i>j),shifts[i]-shifts[j]].astype(np.int64)
    def conflict(a,b):
        return any(impossible(x+y) for x in a for y in b)
    stats.update(competition=0,components=0,overflow=0,variable=0,within_cuts=0,cross_cuts=0,paths=0)
    audit=dict(nodes=0,products=0,group_splits=0,arm_stop='',rows=[],completed=0)
    if 'policy' in stats:stats['audit']=audit
    tracks=stats.setdefault('tracks',[])
    stats.update(greedy_s=0.,leaf_s=0.,fold_s=0.,joint_s=0.)
    def search():
        groups=[];fixed=[]
        for im,v in enumerate(overlaps):
            for block in components(v,p[im]):
                time_check()
                tic=clock()
                stats['components']+=1
                stats['competition']+=int(len(block)>1)
                ids=sorted([im*q+i for i in block],key=lambda i:(rank[i],i))
                lists=[[i for i in ids if src[i]==a] for a in (False,True)]
                paths=[]; orders=[]
                nodes=pruned=0
                stop=''
                def walk(a,b,order,tests):
                    nonlocal nodes,pruned,stop
                    if stop:return
                    time_check()
                    if policy['global_nodes'] is not None and audit['nodes']>=policy['global_nodes']:
                        raise TimeoutError('global_nodes')
                    if policy['nodes'] is not None and nodes>=policy['nodes']:
                        stop='nodes'
                        return
                    nodes+=1
                    audit['nodes']+=1
                    if not a and not b:
                        tick=clock()
                        u=np.asarray(order)
                        labs=hits(v[u%q],None).astype(bool)
                        tick2=clock()
                        stats["greedy_s"]+=tick2-tick
                        certain=np.flatnonzero(c[im,u%q])
                        end=certain[-1]+1 if len(certain) else 0
                        first=np.where(labs,early[u],n+1)
                        last=np.where(labs & (np.arange(len(u))<end),late[u],n+1)
                        paths.append((np.sort(last,1),np.sort(first,1),tests))
                        stats["leaf_s"]+=clock()-tick2
                        orders.append((tuple(order),labs))
                        if len(paths)>policy['paths']:stop='paths'
                        return
                    for side,d in enumerate((a,b)):
                        if stop:return
                        if not d:continue
                        i=d[0];extra=[]
                        if order and src[order[-1]]!=src[i]:
                            w=comparison(order[-1],i)
                            if impossible(w):
                                pruned+=1
                                continue
                            if conflict([w],tests):
                                pruned+=1
                                stats['within_cuts']+=1
                                continue
                            extra=[w]
                        walk(a if side else a[1:],b[1:] if side else b,order+[i],tests+extra)
                if len(ids)<=128:walk(*lists,[],[])
                else:stop='vertices'
                stop=stop or discard_reason(paths,policy['paths'])
                tracks.append((im,ids,stop,orders,paths))
                if stop:
                    # Include every possible count in this block, never its partial paths.
                    stats['overflow']+=1
                    fixed.append((np.full((10,len(ids)),n+1),np.ones((10,len(ids)),int)))
                elif len(paths)==1:fixed.append(paths[0][:2])
                else:groups.append(paths)
                stats['paths']+=len(paths)
                audit['completed']+=int(not stop)
                if 'policy' in stats:
                    mat=v[block]>=.5
                    audit['rows'].append(dict(image=im,index=stats['components'],s=len(ids),
                      GT=int(mat.any(0).sum()),edges=int(mat.sum()),s0=len(lists[0]),s1=len(lists[1]),
                      paths=len(paths),nodes=nodes,partial=nodes-len(paths),pruned=pruned,
                      stop=stop,elapsed=clock()-tic))
        stats['variable']=len(groups)
        def collapse(paths):
            return np.maximum.reduce([x[0] for x in paths]),np.minimum.reduce([x[1] for x in paths])
        def envelope(pairs):
            def count(a):return np.stack([np.bincount(np.minimum(r,n+1),minlength=n+2)[1:n+1].cumsum() for r in a])
            return tuple(count(np.concatenate([x[i] for x in pairs],1)) if pairs else np.zeros((10,n),int) for i in (0,1))
        mark=clock()
        separate=envelope(fixed+[collapse(group) for group in groups])
        stats['fold_s']=clock()-mark
        mark=clock()
        if len(groups)<2:return separate,separate
        current=groups[0]
        for group in groups[1:]:
            if len(current)*len(group)>policy['group']:
                audit['group_splits']+=1
                fixed.append(collapse(current));current=group
                continue
            new=[]
            for l,u,t in current:
                for a,b,s in group:
                    time_check()
                    if policy['products'] is not None and audit['products']>=policy['products']:
                        raise TimeoutError('products')
                    audit['products']+=1
                    if conflict(t,s):
                        stats['cross_cuts']+=1
                        continue
                    new.append((np.sort(np.c_[l,a],1),np.sort(np.c_[u,b],1),t+s))
            if not new:raise TimeoutError('empty_product')
            current=new
        joined=envelope(fixed+[collapse(current)])
        stats['joint_s']=clock()-mark
        return separate,joined
    try:
        result=search()
        time_check()
        return result
    except TimeoutError as exc:
        audit['arm_stop']=str(exc)
        neutral=(np.zeros((10,n),int),np.full((10,n),n,int))
        return neutral,neutral
    finally:
        audit['wall']=clock()-start
