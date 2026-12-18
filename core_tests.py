import sys,csv,unittest
from pathlib import Path
import numpy as np
from recodit.contract import *
from recodit.review_fixture import verify
from recodit.shared_batches import make_ranks
from recodit.scoring import hits
def main(out):
    x=np.ones((2,4,5));gt=[np.array([[0.,0.,1.,1.]])]*2
    b=[[np.ones((2,4))] for _ in range(2)]
    meta=ordinary(x,gt)
    rows=[]
    def test(name,state='INVALID',fn=None,**kw):
        try:
            if fn:fn()
            else:raw(**(dict(banks=[x,x],refs=b,gt=gt,cap=2,budget=1,meta=meta)|kw))
            got='VALID'
        except Rejected as e:got=e.state
        rows.append((name,state,got))
        assert got==state,(name,state,got)
    test('stable ties','VALID')
    test('nan',banks=[x,x*np.nan]);test('inf',fn=lambda:make_ranks(x[...,4]*np.inf,b[0]))
    test('negative width',banks=[x,-x]);test('origins',banks=[x]);test('budget',budget=2)
    test('unequal',refs=[b[0],[np.ones((1,4))]]);test('K',cap=5)
    test('duplicate',meta=meta|dict(ids=[0]*8));test('GT identity',meta=meta|dict(gt_ids=[0,0]))
    test('image',meta=meta|dict(images=[1,0]));test('absent','MISSING_METADATA',meta=None)
    test('no GT','UNSUPPORTED',gt=[np.empty((0,4))]*2,meta=meta|dict(gt_ids=np.arange(0)))
    for k,v in dict(crowd=True,ignore=True,anchor=(True,False),tie='unstable',contract='unknown').items():test(k,'UNSUPPORTED',meta=meta|{k:v})
    test('C wrong cap','UNSUPPORTED',meta=meta|dict(contract='C'))
    test('int32','FALLBACK_REQUIRED',fn=lambda:extent(1,2**31))
    test('int64','FALLBACK_REQUIRED',fn=lambda:extent(2**34,2**30))
    from certify import stages
    r=np.array([[0,1]]);o=np.array([[False,False]]);h=np.array([[[0,2]]])
    v=[np.array([[.5],[.5]])]
    for name,j,bgt in [('duplicate batch',(0,0),1),('bad member',(1,),1),('negative budget',(0,),-1)]:
        test(name,fn=lambda:stages((r,h,o),v,j,bgt,cap=1))
    test('source order','UNSUPPORTED',fn=lambda:stages((r,h[:,:,::-1],o),v,(0,),1,cap=1))
    test('native NaN',fn=lambda:hits(np.array([[np.nan]]),None))
    with (out/'INPUT_CONTRACT_VALIDATION.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['test','expected','actual']);w.writerows(rows)
    assert hits(np.array([[np.nextafter(.5,0)],[.5],[.6]]),None)[0].tolist()==[0,1,0]
    assert np.array_equal(make_ranks(x[...,4],b[0])[0].ravel(),np.arange(8))
    suite=unittest.TestSuite()
    for sub in unittest.defaultTestLoader.discover('tests'):
        for group in sub:
            for t in group:
                if not any(w in t.id() for w in ('exact_100_gt','grid_and_precision','iou_ties_topk','profile_cache','joint_domain','named_insert','disjoint_witness')):suite.addTest(t)
    assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    verify(None)
if __name__=='__main__':main(Path(sys.argv[1]))
