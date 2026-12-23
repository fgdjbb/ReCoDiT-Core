"""Rebuild numerical tables and audit trajectories. All AP entries use points."""
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter,defaultdict
from itertools import groupby
from statistics import median
from math import comb
import sys,csv,gzip,hashlib
if not __debug__:raise ValueError('Assertions required')
d=Path(__file__).resolve().parents[1]/'results'
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
def rows(name):
    path=d/name
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def emit(name,data):
    data=list(data)
    with (out/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]))
        wr.writeheader()
        wr.writerows(data)
    print(name,len(data),data[0] if len(data)<12 else '')
def key(r):return (r['cat'],int(r['K']),r['arm'])
def sha(v):return hashlib.sha256(v.encode()).hexdigest()
def passed(x,t):return x>=t if t else x>0
catalog=rows('EV2/697.csv')
assert len(catalog)==697
swap=[];stability=[];decisions=[];settings=[]
grid=rows('EV2/Grid_697.csv')
ev=[x for x in grid if x['primary']=='1']
assert len(ev)==640 and all(x['Fixed']==x['Enumeration']!='Abstain' for x in ev)
assert sum(x['Enumeration']=='Abstain' for x in grid)==6
stability.append(dict(study='EV2',N=len(ev),all_pass=sum(x['Enumeration']=='Accept' for x in ev),all_fail=sum(x['Enumeration']=='Reject' for x in ev),mixed=0))
assert stability[0]['all_pass']==42
ss=[]
for p,q,tag in [('I','qr','qr_repeat'),('II','qr_next','qr_next')]:
    prefix='study/'+q
    arm={key(r):r for r in rows(prefix+'/arms.csv')}
    panels=rows(prefix+'/panels.csv')
    car=next(r for r in panels if r['cat']=='Car')
    settings.append({t:car[t] for t in ['images','eligible','pairs','cut','gt','participating']})
    scope={(x['scheme'],x['subset']):x for x in rows(prefix+'_scope/scope.csv') if x['cat']=='Car' and x['K']=='100'}
    gains=[float(scope[x]['gain']) for x in [('raw','all'),('raw','linked'),('ordinal','linked')]]
    assert scope['raw','linked']['written']==car['eligible']==scope['ordinal','linked']['written']
    assert all(x['baseline']==arm['Car',100,'SS']['Y0'] for t,x in scope.items() if t[0] in ('raw','ordinal'))
    swap.append(dict(system='Cascade-DETR '+p,positions=car['eligible'],all=gains[0],local_raw=gains[1],local_rank=gains[2]))
    # The fresh export must match the historical rational trajectory digest for every arm.
    tests=defaultdict(list)
    for x in rows(prefix+'/grid.csv'):tests[key(x)].append(x)
    same=rows('study/'+tag+'/same_box.csv')
    seen=set();counts=Counter()
    for k,group in groupby(rows(prefix+'/trajectory.csv.gz'),key=key):
        t=list(group);seen.add(k);a=arm[k]
        assert len(t)==697 and len(tests[k])==41
        assert sha('|'.join(x['AP_R'] for x in t))==a['digest']
        base=Q(t[0]['Y0_R']);assert float(base)==float(a['Y0'])
        v=[Q(x['AP_R'])-base for x in t]
        assert [float(v[0]),float(min(v)),float(max(v))]==[float(a[x]) for x in ('empty','lo','hi')]
        assert v.index(min(v))==int(a['zmin']) and v.index(max(v))==int(a['zmax'])
        for z,x in enumerate(t):
            assert int(x['z'])==z and x['Y0_R']==t[0]['Y0_R'] and float(x['gain'])==float(v[z])
            assert x['S']==(catalog[z]['batches'].replace('|','+') or '∅')
        for x in tests[k]:
            m=Q(x['m']);ans=[passed(y,m) for y in v];n=sum(ans)
            label='A' if n==697 else 'R' if n==0 else 'M'
            assert x['truth']==label and int(x['num_pass'])==n and x['point']==('A' if ans[0] else 'R')
            assert all(x[t] in (label,'U') for t in ['Full','Fast-G','Hybrid','Exact-local'])
            if label=='M':
                z=ans.index(not ans[0]);assert int(x['z'])==z and x['S']==t[z]['S']
            if x['primary']=='1':
                counts[label]+=1
                decisions.append(dict(panel=p,cat=k[0],K=k[1],arm=k[2],threshold=x['m'],passes=n,outcome=label,Full=x['Full']))
        if k==('Car',100,'SS'):
            assert len(same)==697
            assert all(r['S']==t[z]['S'] and float(r['car_gain'])==float(v[z]) for z,r in enumerate(same))
            fbase=float(rows(prefix+'_scope/change.csv')[0]['F0'])
            yes=[y>=Q(1,4) for y in v]
            z=yes.index(not yes[0]);nz=sum(float(r['official'])-fbase>=.25 for r in same)
            assert (sum(yes),nz,z)==((460,431,5) if p=='I' else (608,608,2))
            assert min(v)>0 and all(float(r['official'])>fbase for r in same)
            if p=='II':assert (car['images'],same[z]['changed_local_images'],same[z]['changed_tp_position_lists'])==('254','0','9')
            ss.append(dict(panel=p,anchor=float(v[0]),low=float(min(v)),high=float(max(v)),positive=sum(x>0 for x in v),ge025=sum(yes),first_change=z,batches=t[z]['S'],gain=float(v[z]),float_ge025=nz))
    assert seen==set(arm)==set(tests)
    assert [counts[c] for c in 'ARM']==([58,188,10] if p=='I' else [32,149,11])
    stability.append(dict(study=p,N=sum(counts.values()),all_pass=counts['A'],all_fail=counts['R'],mixed=counts['M']))
b=next(r for r in rows('study/bridge_DINO.csv') if r['cat']=='Car' and r['K']=='100' and r['arm']=='SS')
swap.append(dict(system='DINO',positions=b['pairs'],all=b['C_minus_A'],local_raw=b['Craw'],local_rank=b['Cordinal']))
assert [[round(float(r[k]),5) for k in ['all','local_raw','local_rank']] for r in swap]==[[1.77380,-3.50686,.46899],[1.03121,-3.65756,.02839],[.62554,1.28052,-.03256]]
emit('T3_Car',settings);emit('T4',swap);emit('T7A',stability);emit('T7B_S5_3',ss);emit('Cascade_primary',decisions)
bikes=sorted(sum([rows('study/bike/'+str(i)+'.csv') for i in range(3)],[]),key=lambda x:int(x['z']))
assert [int(r['z']) for r in bikes]==list(range(697))
vals=[]
for s in rows('study/bike/summary.csv'):
    k=s['design'];v=[float(r[k+'_gain']) for r in bikes]
    assert min(v)==float(s['minR']) and max(v)==float(s['maxR']) and sum(x>=.25 for x in v)==int(s['passR'])
    vals.append(dict(design=k,minR=min(v),maxR=max(v),passes=s['passR']))
emit('T5',vals)
# Rebuild the EV1 ex-post sample, keeping its order and the outside option.
cat=rows('EV1/ReferenceCatalogues/final.csv')
assert [x['batches'] for x in cat]==[x['batches'] for x in catalog]
sample=[0]+sorted(range(1,697),key=lambda i:bytes.fromhex(sha('EV2/sample/'+cat[i]['batches'])))[:19]
y0=Q(rows('EV1/Certificates/natural_Car_20/native.csv')[0]['AP_R'])
ev1=rows('EV1/natural_Car_20.csv')
losses=[]
for z,r in enumerate(ev1):
    xs=Q(r['xs']);assert xs>max(Q(r[t]) for t in ('ss','sx','xx'))
    losses.append(dict(z=z,batches=cat[z]['batches'],gain=float(xs-y0),sampled=int(z in sample),loss=int(xs<y0),ge025=int(xs-y0>=Q(1,4))))
assert len(losses)==697 and sum(x['loss'] for x in losses)==21 and sum(x['ge025'] for x in losses)==18
assert not any(losses[i]['loss'] or losses[i]['ge025'] for i in sample)
assert next(r['z'] for r in losses if r['loss'])==65 and min(losses,key=lambda x:x['gain'])['z']==620
emit('S5_4_EV1',losses)
margins=[r for r in rows('EV1/EV1_MARGIN_COVERAGE.csv') if r['panel'] in ('natural','challenge')]
v1=[sum(int(x[k])!=0 for x in margins) for k in ('Exact-local','Hybrid','Fast-G','Full','Exact')]
v2=[sum(x[k]!='Abstain' for x in ev) for k in ('Exact-local','Hybrid','Full','Enumeration')]
assert v1==[1266,1277,1277,1277,1379] and v2==[637,638,638,640]
bdd=[x for x in rows('fitted/J12_2_CONTRAST_RESULTS.csv') if x['target'] in ('CZ','CM','E') and x['case'].startswith('B')]
bv=[sum(int(r['direction'])!=0 for r in bdd if r['method']==k) for k in ['M0','Fast-G','M3']]
bv.append(sum(float(r['ref_lo'])>0 or float(r['ref_hi'])<0 for r in bdd if r['method']=='M3'))
assert bv==[27,28,28,28],bv
emit('T6',[dict(study=k,total=n,local=v[0],refined=v[1],replay=v[-1]) for k,n,v in [('BDD',33,bv),('EV1',len(margins),v1),('EV2',len(ev),v2)]])
cost=[]
for x in rows('fitted/J12_2_DIRECT_COST.csv'):
    y=next(r for r in rows('fitted/J12_2_CONFIGURATION_COST.csv') if r['method']=='M3' and r['case']==x['case'])
    cost.append(dict(case=x['case'],choices=x['choices'],Full_s=y['prepared_s'],replay_s=x['prepared_s']))
emit('T8_BDD',cost)
trials=rows('study/race_trials.csv');times=[]
for method in ['Replay','Spaced','Exact-local','Hybrid','Full']:
    a=[r for r in trials if r['n']=='16' and r['workers']=='1' and r['method']==method]
    assert len(a)==3 and len(set(r['fallbacks'] for r in a))==1
    times.append(dict(method=method,fallbacks=a[0]['fallbacks'],median_s=median(float(r['batch_s']) for r in a)))
assert [round(x['median_s'],2) for x in times]==[47.99,26.93,324.31,315.88,311.05]
emit('T8_EV2_S15',times)
emit('T8_nuImages',[dict(batches=n,per_batch=1080//n,choices=sum(comb(n,j) for j in range(n//5+1))) for n in (15,30,60)])
hist=defaultdict(dict)
for r in rows('fitted/EV2_HISTORICAL_HYBRID_RESULTS.csv'):
    if r['target']=='D':hist[r['case']][r['method']]=float(Q(r['U_R'])-Q(r['L_R']))
emit('S14_Fig6a',[dict(case=k,local=v['Exact-local'],Hybrid=v['Hybrid'],Full=v['Full'],reduction_pct=100*(1-v['Full']/v['Exact-local'])) for k,v in hist.items()])
emit('S13_native',[dict(model=x['model'],AP=x['AP'],AP50=x['AP50'],AP75=x['AP75']) for x in rows('EV2/EV2_FULL_COCO_NATIVE_AP.csv')])
emit('S13_grid',[dict(method=k,**{a:sum(x[k]==a for x in grid) for a in ['Accept','Reject','Abstain']}) for k in list(grid[0])[6:-1]])
math=rows('math/J12_2_SYNTHETIC_VERIFICATION.csv')
assert len(math)==89 and not any(int(x['violations']) for x in math)

# Preserve the negative evidence and the separately sampled review.
w=rows('fitted/byday/7373-P_w.csv')
b=next(x for x in w if x['z']=='0')
v=next(x for x in w if x['z']=='3')
assert round(float(b['SS']),6)==-.000688 and round(float(v['SS']),6)==.000281
assert v['location']=='boston-seaport' and int(v['ref_images'])==106
f=next(x for x in rows('fitted/byday/7373-F_groups.csv') if x['group']=='all' and x['quantity']=='SS' and float(x['m'])==0)
assert float(f['min'])>0 and f['N']==f['passed']
emit('S5_4_vehicle_day',[{k:r[k] for k in ['panel','z','S','ref_images','location','SS']} for r in (b,v)])
r=rows('review/classification.csv')
count=Counter(x['need'] for x in r if x['group']=='main')
assert count=={'U0':9,'U1':19,'U2':2,'X':10} and len(r)==51
frame=rows('review/coverage.csv')
assert len(frame)==15 and sum(int(x['n_index']) for x in frame)==25401
assert len(rows('review/candidates.csv'))==348 and len(rows('review/draw.csv'))==40
emit('S16',[dict(group=g,**Counter(x['need'] for x in r if x['group']==g)) for g in ['main','target']])

print('All checks passed. R is distinct from floating COCOeval. Timings are historical.')
