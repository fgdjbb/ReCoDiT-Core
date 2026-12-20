from cost import mech,np
def refine(curve,g):
 low,high=curve
 i=np.arange(1,1+curve.shape[-1],dtype=np.int64)
 a=i+np.maximum.accumulate((low-i)[:,::-1],axis=1)[:,::-1]
 b=i+np.minimum(0,np.minimum.accumulate(high-i,axis=1))
 assert np.all((a<=b)&(a>=low)&(b<=high)&(a>=0)&(b<=g))
 return mech.ap([a,b],g),np.count_nonzero(a-low)+np.count_nonzero(b-high)
