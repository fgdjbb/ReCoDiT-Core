"""Reconstruct the formal width decomposition using only archived R fractions.

python -B verification/relaxation.py OUTPUT after fetching ledger
Optional --records DIR reads results/EV1 after fetching events1 and checks
the paired rows and certificate prefix arrays as well (requires numpy).
"""
import argparse
import csv
from fractions import Fraction as R
from itertools import combinations, product
from pathlib import Path

ARMS = ('SS','SX','XS','XX')
C = dict(D=(-1,0,0,1), E=(0,1,-1,0), CZ=(-1,1,-1,1), CM=(-1,-1,1,1))
METHODS = ('Exact-local','Hybrid','Fast-G','Full','Intersection')
LABELS = ('Exact-local','Intersection','MarginalOracle','Exact')
HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Run with assertions enabled')

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(out,name,rows):
    with (out/('EV1_'+name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def interval(coef,arms):
    terms=[(v*a,v*b) for v,(a,b) in zip(coef,arms,strict=True)]
    return sum(map(min,terms)),sum(map(max,terms))

def decision(bounds,m):
    a,b=bounds
    if not m:
        return int(a>0)-int(b<0)
    return int(a>=m)-int(b<=-m)

def width(pair):
    return pair[1]-pair[0]

def frac(x):
    return 'NA' if x is None else f'{float(x):.12f}'

def check_curves(folder,gt,cert):
    import numpy as np
    def ap(slices):
        total=R()
        for row in slices:
            assert np.all(row[1:]>=row[:-1]) and row[-1]<=gt
            # Descending prefix lengths, update the suffix maximum at jumps.
            positions=np.flatnonzero(np.r_[True,row[1:]!=row[:-1]])
            best=R()
            gate=100
            for i in positions[::-1]:
                n=int(row[i])
                while gate*gt>100*n:
                    total+=best
                    gate-=1
                best=max(best,R(n,int(i)+1))
            total+=(gate+1)*best
        return 10*total/101
    with np.load(folder/'prefix.npz') as data:
        fast,full,cap=(data[m] for m in ('Fast-G','Full','Intersection'))
        assert np.array_equal(cap[0],np.maximum(fast[0],full[0]))
        assert np.array_equal(cap[1],np.minimum(fast[1],full[1]))
        assert data['TP_counts'].shape==(697,10)
        assert data['TP_counts'].sum()==len(data['TP_positions'])
        for method,stored in cert.items():
            curves=data[method]
            assert curves.shape[:2]==(2,10) and (curves[0]<=curves[1]).all()
            assert tuple(map(ap,curves))==stored,(folder,method)

def main(out,records=None):
    base=records or (HERE.parent/'results/EV1')
    catalogue=read(base/'ReferenceCatalogues/final.csv')
    subsets=[s for t in range(4) for s in combinations(range(16),t)]
    assert len(catalogue)==len(subsets)==697
    for i,(row,s) in enumerate(zip(catalogue,subsets)):
        assert (int(row['z']),row['batches'])==(i,'|'.join(map(str,s)))
    def index(file,*keys):
        data=[r for r in read(base/('EV1_'+file+'.csv')) if r['panel'] in ('natural','challenge')]
        d={tuple(r[k] for k in ('panel','category','K',*keys)):r for r in data}
        assert len(data)==len(d)
        return d
    archive=index('CERTIFICATE_COMPARISON','quantity','method')
    grid=index('MARGIN_COVERAGE','quantity','margin')
    assert len(grid)==48*41
    rows,decisions,arm_rows=[],[],[]
    for cell in product(('natural','challenge'),('Car','Person','Chair'),('100','20')):
        case='_'.join(cell)
        attrs=dict(zip(('panel','category','K'),cell))
        scores,ends=[],[]
        for arm in ARMS:
            folder=base/'Certificates'/case/arm
            actual=read(folder/'exact.csv')
            assert [r['z'] for r in actual]==list(map(str,range(697)))
            y=[R(r['AP_R']) for r in actual]
            cert={r['method']:(R(r['L']),R(r['U'])) for r in read(folder/'endpoints.csv')}
            assert set(cert)==set(METHODS)|{'Graph','GT-prefix'}
            a,b=min(y),max(y)
            assert all(0<=l<=a<=b<=u<=100 for l,u in cert.values())
            if records:
                meta,=read(folder/'competition.csv')
                assert all(meta[k]==v for k,v in dict(**attrs,arm=arm).items())
                check_curves(folder,int(meta['ordinary_GT']),cert)
            arm_rows.append(dict(**attrs,arm=arm,a=a,b=b,argmin=y.index(a),argmax=y.index(b),
                                 L_cert=cert['Intersection'][0],U_cert=cert['Intersection'][1]))
            scores.append(y)
            ends.append(cert)
        paired=list(zip(*scores,strict=True))
        if records:
            independent=read(records/'IndependentReplay'/(case+'.csv'))
            assert len(independent)==697
            for z,r in enumerate(independent):
                assert int(r['z'])==z and tuple(R(r[a.lower()]) for a in ARMS)==paired[z]
        marginals=[(min(y),max(y)) for y in scores]
        for q,cs in C.items():
            key=cell+(q,)
            co=[R(n,2 if q in ('CZ','CM') else 1) for n in cs]
            values=[sum(c*y for c,y in zip(co,p)) for p in paired]
            if records:
                assert values==[R(r[q]) for r in independent]
            ranges={m:interval(co,[d[m] for d in ends]) for m in METHODS}
            ranges['Exact']=(min(values),max(values))
            for m,pair in ranges.items():
                archived=archive[key+(m,)]
                assert pair==(R(archived['lo_exact']),R(archived['hi_exact']))
            ranges['MarginalOracle']=interval(co,marginals)
            local,cert,marg,exact=(ranges[m] for m in LABELS)
            assert local[0]<=cert[0]<=marg[0]<=exact[0]<=exact[1]<=marg[1]<=cert[1]<=local[1]
            wc,wm,we=map(width,(cert,marg,exact))
            within,loss,total=wc-wm,wm-we,wc-we
            assert wc>=wm>=we>=0 and min(within,loss)>=0 and within+loss==total
            assert within==sum(abs(c)*(width(d['Intersection'])-width(a)) for c,d,a in zip(co,ends,marginals))
            fields=dict(**attrs,response=q)
            line=dict(fields,contract='R',choices=697,method='Intersection',argmin=values.index(exact[0]),argmax=values.index(exact[1]))
            for name,pair in zip(('local','cert','marg','exact'),(local,cert,marg,exact)):
                for letter,value in zip(('L','U','W'),(*pair,width(pair))):
                    line[letter+'_'+name]=value
            line.update(within_arm=within,loss_of_pairing=loss,total=total,
                        within_share=within/total if total else 'NA',pairing_share=loss/total if total else 'NA')
            line.update({k+'_display':frac(v) for k,v in line.items() if isinstance(v,R)})
            rows.append(dict(line,checks='PASS'))
            for j in range(41):
                m=R(j,20)
                signs={method:decision(pair,m) for method,pair in ranges.items()}
                recorded=grid[key+(str(float(m)),)]
                assert R(recorded['margin'])==m
                assert all(signs[t]==int(recorded[t]) for t in (*METHODS,'Exact'))
                assert len({signs[t] for t in METHODS[1:]})==1
                assert all(s in (0,signs['Exact']) for s in signs.values())
                assert [abs(signs[t]) for t in LABELS]==sorted(abs(signs[t]) for t in LABELS)
                decisions.append(dict(fields,j=j,margin=m,**signs,checks='PASS'))
    assert len(arm_rows)==len(rows)==48 and len(decisions)==1968
    summary=[]
    for q in (*C,'All'):
        group=[r for r in rows if q=='All' or r['response']==q]
        subset=[r for r in decisions if q=='All' or r['response']==q]
        totals={k:sum(r[k] for r in group) for k in ('within_arm','loss_of_pairing','total')}
        pct=frac(100*totals['within_arm']/totals['total'] if totals['total'] else None)
        item=dict(response=q,tasks=len(group),**{k:frac(v) for k,v in totals.items()},within_percent=pct,
                  **{k:sum(bool(r[k]) for r in subset) for k in LABELS})
        print(item)
        summary.append(item)
    out.mkdir(exist_ok=True,parents=True)
    for name,data in [('RELAXATION_DECOMPOSITION',rows),('MARGINAL_ORACLE_DECISION_AUDIT',decisions),
                      ('RELAXATION_SUMMARY',summary),('ARM_EXTREMA',arm_rows)]:
        write(out,name,data)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--records',type=Path)
    args=parser.parse_args()
    main(args.output,args.records)
