from decide import *
bank=EV2/'Code'
sys.path[:0]=[str(bank/'core'),str(bank)]
import hybrid
from ablation import mechanism as mech
def payload(d,a,n):
 r,mask,dst,src=rmapping(d,a,n)
 R=16 if n==8 else n
 ha=increments(d['sc'][0].ravel(),d['ref'][0],R)[:n]
 hb=increments(d['sc'][1].ravel()[src],d['ref'][1],R)[:n]
 ha[:,dst]=hb
 return (r,ha.reshape(n,*r.shape),mask)
