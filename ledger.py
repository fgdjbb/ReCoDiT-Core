"""Validated compressed envelopes. Trust identities only from a pinned external manifest."""
import hashlib,json
from fractions import Fraction as F
from recodit.review_verify import grid

def require(ok,why):
    if not ok:raise ValueError(why)

def levels(x,g,n):
    require(type(g) is int and 0<g<2**53 and type(n) is int and 0<=n<2**53,'G/N')
    require(type(x) is list and len(x)==10,'incomplete threshold grid')
    for v in x:
        require(type(v) is list and bool(v)==bool(n),'missing initial event')
        i,t=0,-1
        for e in v:
            require(type(e) is list and len(e)==2 and all(type(a) is int for a in e),'integer pairs')
            k,u=e
            require((i or k==1) and i<k<=n and t<u<=min(k,g),'invalid jump')
            i,t=k,u

def le(a,b):
    for x,y in zip(a,b,strict=True):
        j=0
        for k,t in x:
            while j+1<len(y) and y[j+1][0]<=k:j+=1
            require(t<=y[j][1],'crossed prefix or nonnested methods')

def recalc(pair,g,n):
    require(type(pair) is list and len(pair)==2 and all(type(d) is dict and set(d)=={'ap','events'} for d in pair),'endpoint schema')
    l,u=[d['events'] for d in pair]
    for x in (l,u):levels(x,g,n)
    le(l,u)
    r=[sum(sum(grid(v,g,'R')) for v in side)*F(10,101) for side in (l,u)]
    require(r[0]<=r[1] and [str(t) for t in r]==[d['ap'] for d in pair],'wrong endpoint')
    return r

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def nested(records,identity,hashes):
    methods=('local','separate','component')
    require(set(identity)=={'input','panel','arm','catalog','support','G','N','contract','thresholds','version'} and
            identity['contract']=='R' and identity['version']=='R11-jumps-v1' and
            identity['thresholds']=='numpy.linspace(.5,.95,10)' and all(identity[k] for k in ('input','panel','arm','catalog','support')),'protocol')
    require(len(records)==3 and set(hashes)==set(methods),'method count')
    old=None
    for (key,meta,pair),name in zip(records,methods,strict=True):
        require(key==name and meta==identity and hashes[name]==digest(pair),'method, identity or payload')
        recalc(pair,identity['G'],identity['N'])
        if old is not None:
            le(old[0]['events'],pair[0]['events'])
            le(pair[1]['events'],old[1]['events'])
        old=pair
