"""Independent event-to-fraction propagation, exhaustive key coverage and sign checks."""
import csv,json,gzip,hashlib,sys
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
from recodit.review_verify import grid,ledgers

def choices(j,b):
    for i in range(b+1):
        for s in combinations(range(j),i):yield '|'.join(map(str,s))
from ledger import recalc, require, nested, digest, le, levels
def effects(bounds):
    ss,sx,xs,xx=bounds
    def sub(a,b):return [a[0]-b[1],a[1]-b[0]]
    d,e=sub(xx,ss),sub(sx,xs)
    return dict(D=d,E=e,CZ=[(x+y)/2 for x,y in zip(d,e)],CM=[x/2 for x in sub(d,e)])
def direction(pair):return int(pair[0]>0)-int(pair[1]<0)
def main(root,out):
    if not __debug__:raise ValueError('enable checks')
    def rows(f):return list(csv.DictReader((root/'records'/f).open()))
    pinned=json.loads(Path(__file__).with_name('ledger_hashes.json').read_text())
    def load(f):
        buf=gzip.decompress((root/f).read_bytes()) if f.endswith('.gz') else (root/f).read_bytes()
        require(hashlib.sha256(buf).hexdigest()==pinned[f],'truncated or untrusted payload '+f)
        return json.loads(buf)
    for name in ('aligned','crossed'):
        for item in load('history/'+name+'.json'):
            for curves in item['prefix'].values():
                require(all(t['gt']==1516 and t['positions']==48000 for t in curves),'history sizes')
                l,u=([t[e] for t in curves] for e in ('lower','upper'))
                levels(l,1516,48000)
                levels(u,1516,48000)
                le(l,u)
    expected=json.loads(Path('EXPECTED_OUTPUTS.json').read_text())['fitted']
    summary={};total=0
    for key,info in expected.items():
        buf=gzip.decompress((root/'events'/(key+'.json.gz')).read_bytes())
        assert hashlib.sha256(buf).hexdigest()==info['digest']
        data=json.loads(buf);d={}
        n=32000 if key=='common' else 48000
        require(data['key']==key and data['gt']==(3277 if key=='common' else 1516),'fitted identity')
        for label,a in data['arms'].items():
            ident=dict(input=info['input_sha256'],panel=key,arm=label,catalog=data['legal'],support=data['signature'],G=data['gt'],N=n,contract='R',thresholds='numpy.linspace(.5,.95,10)',version='R11-jumps-v1')
            group=[(m,ident,a[m]) for m in ('local','separate','component')]
            # The containing blob was authenticated above, binding both method and metadata.
            nested(group,ident,{m:digest(p) for m,_,p in group})
        for m in ('graph','local','separate','component'):
            arms={k:recalc(a[m],data['gt'],n) for k,a in data['arms'].items()}
            d[m]=[arms['xx'][0]-arms['ss'][1],arms['xx'][1]-arms['ss'][0]]
            assert list(map(str,d[m]))==data['D'][m]
        summary[key]=dict(D={m:list(map(str,v)) for m,v in d.items()},margin_1=d['component'][1]<=-1)
        if 'sx' in arms:summary[key]['effects']={k:list(map(str,v)) for k,v in effects(list(arms[n] for n in ('ss','sx','xs','xx'))).items()}
        if key=='7373-P':controls=data['controls']
        if key=='common':
            archived=[t for t in rows('four_arm.csv') if t['b']=='3']
            dd=[]
            for choice,t,x in zip(choices(16,3),archived,data['oracle'],strict=True):
                assert choice==t['choice'] and json.loads(t['fractions'])==x
                dd.append(F(x[3])-F(x[0]))
            assert len(dd)==697 and d['component'][0]<=min(dd)<=max(dd)<=d['component'][1]
            summary['BDD697_R']=[str(min(dd)),str(max(dd))]
        if key.endswith(('-P','-F')):
            limits=[list(map(float,x)) for x in [arms['ss'],arms['xx'],d['component']]]
            values=[]
            with gzip.open(root/'records'/(key+'.replay.selections.csv.gz'),'rt') as h:
                for s,row in zip(choices(19,8),csv.DictReader(h),strict=True):
                    assert row['choice']==s
                    for k,(l,u) in zip(('Yss','Yxx','aligned'),limits):
                        assert l-1e-10<=float(row[k])<=u+1e-10
                    values.append(float(row['aligned']))
            assert len(values)==169766
            total+=len(values);summary[key]['F']=[min(values),max(values)]
    assert total==679064
    summary['float_rows']=total
    support=rows('SUPPORT_REFERENCE_CERTIFICATES.csv');neg=both=draws=0
    for t in support:
        if t['seed']=='0':continue
        key=t['policy']+'-'+t['seed']
        assert controls[key]==[t['support'],t['link']]
        z=[recalc(b,1516,48000) for b in load('supports/'+key+'.json.gz')]
        assert json.loads(t['fractions'])==[list(map(str,b)) for b in z]
        s={k:direction(b) for k,b in effects(z).items()}
        assert all(v==int(t[k+'_sign']) for k,v in s.items())
        neg+=s['E']==-1;both+=s['E']==s['CZ']==s['CM']==-1;draws+=1
    assert (draws,neg,both)==(96,29,27)
    summary['draws_negative_both']=[draws,neg,both]
    g,diag=load('diagnostics/diagnostics.json.gz')
    truth=rows('INDEPENDENT_EVALUATION_TRUTH.csv')
    for m in ('A5','A6-LocalTopK'):
        strict=answered=decisions=0
        for name,v in diag.items():
            z=[recalc(b,g,6400) for b in v[m]]
            an=effects(z)
            history=[t for t in truth if t['condition']==name]
            actual={k:[] for k in ('CZ','CM','E')}
            for s,t,w in zip(choices(6,2),history,v['truth'],strict=True):
                assert t['choice']==s and json.loads(t['rational'])==w
                p=list(map(F,w))
                assert all(l<=x<=u for (l,u),x in zip(z,p))
                for k in actual:actual[k].append(effects([(x,x) for x in p])[k][0])
            stored=next(t for t in rows('DIAGNOSTIC_CERTIFICATE_RESULTS.csv') if t['condition']==name and t['mode']==m)
            for k,vv in actual.items():
                t=direction([min(vv),max(vv)]);q=direction(an[k])
                assert q==int(stored[k+'_sign']) and q in (0,t)
                strict+=bool(t);answered+=bool(q);decisions+=1
        assert (decisions,strict,answered)==(33,28,27)
        summary[m]=[decisions,strict,answered,decisions-answered,0]
    summary['historic_R_C']=ledgers(out,root)
    (out/'recomputed.json').write_text(json.dumps(summary,indent=2))
    print('R event propagation, F containment, BDD697, support, intervention and restricted C checks passed')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
