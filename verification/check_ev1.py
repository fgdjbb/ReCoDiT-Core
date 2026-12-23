"""Verify both 697-choice panels from the restored ledger files."""
import csv
from fractions import Fraction as Q
from pathlib import Path
if not __debug__:raise ValueError('Enable assertions')
d=Path(__file__).resolve().parents[1]/'results/EV1'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
n=0
for panel in ('natural','challenge'):
    for cat in ('Car','Person','Chair'):
        for k in (20,100):
            key=f'{panel}_{cat}_{k}'
            ref=rows(d/'IndependentReplay'/(key+'.csv'))
            assert len(ref)==697
            for arm in ('SS','SX','XS','XX'):
                base=d/'Certificates'/key/arm
                ep=rows(base/'endpoints.csv')
                ends=[(Q(r['L']),Q(r['U'])) for r in ep]
                assert ends and {'GT-prefix','Graph','Exact-local','Hybrid','Fast-G','Full'}<={r['method'] for r in ep}
                seq=rows(base/'exact.csv')
                assert len(seq)==len(ref)
                for i,(x,y) in enumerate(zip(seq,ref)):
                    assert int(x['z'])==int(y['z'])==i
                    v=Q(x['AP_R'])
                    assert v==Q(y[arm.lower()]) and all(a<=v<=b for a,b in ends)
                    n+=1
assert n==33456
print(n,'stored arm-choice values agree with the separate replay and lie within every supplied interval.')
