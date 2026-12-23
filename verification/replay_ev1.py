"""Rebuild supports and 33,456 arm-choice responses with EV1 numerical predictions."""
from pathlib import Path
import os,sys,time
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study/scripts'))
if not __debug__ or 'EV2_ROOT' not in os.environ:raise SystemExit('Enable assertions and set EV2_ROOT to the prepared working EV2 directory')
import inputs
inputs.EV1=ROOT/'results/EV1'
from cache import load, truth, score, Simple, read, subs, ARMS

def main():
    n=0
    for panel in ('natural','challenge'):
        for cat in ('Car','Person','Chair'):
            d=load(1,'DINO',cat,panel)
            for k in (20,100):
                t0=time.perf_counter()
                y0=score(d['ovs'][0],-d['sc'][0],k)
                assert y0==truth(d,k)[0]
                key=f'{panel}_{cat}_{k}'
                ref=read(inputs.EV1/'IndependentReplay'/(key+'.csv'))
                for arm in ARMS:
                    engine=Simple(d,k,arm)
                    values=[engine.run(s) for s in subs()]
                    assert len(values)==697
                    for i,(v,r) in enumerate(zip(values,ref,strict=True)):
                        if v!=Q(r[arm.lower()]):raise ArithmeticError((key,arm,i,str(v),r[arm.lower()]))
                        n+=1
                    if key=='natural_Car_20' and arm=='XS':
                        print(key,arm,'losses',sum(y<y0 for y in values),'first',next(i for i,y in enumerate(values) if y<y0))
                print(key,'4 x 697 exact matches',round(time.perf_counter()-t0,2),'s',flush=True)
    assert n==33456
    print(n,'exact arm-choice matches')
if __name__=='__main__':main()
