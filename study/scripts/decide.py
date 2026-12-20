"""Classify exact paired values and separate proof, point inference, and sampling."""
from cache import *
import statistics
from fractions import Fraction as F
focus=[0,5,10,20]
def passes(x,m):return x>0 if not m else x>=m
def label(l,u,m):return 'A' if passes(l,m) else 'R' if not passes(u,m) else 'U'
def signed(l,u,m):return 1 if passes(l,m) else -1 if passes(-u,m) else 0
def quant(X):
 a,b,c,d=X;D=d-a;E=b-c
 return [D,E,(D+E)/2,(D-E)/2]
def contrasts(B):
 (al,ah),(bl,bh),(cl,ch),(dl,dh)=B
 return list(zip(quant([ah,bl,ch,dl])[:3]+[(dl-ah-bh+cl)/2],quant([al,bh,cl,dh])[:3]+[(dh-al-bl+ch)/2]))
def wilson(h,n):
 z=1.95996398454;p=h/n;a=z*z/n;c=(p+a/2)/(1+a);d=z*math.sqrt((p*(1-p)+a/4)/n)/(1+a)
 return c-d,c+d
def seq20(ss):
 return [0]+sorted(range(1,len(ss)),key=lambda j:hashlib.sha256(('EV2/sample/'+'|'.join(map(str,ss[j]))).encode()).digest())[:19]
def optstr(S):return '+'.join(map(str,S)) if S else '∅'
