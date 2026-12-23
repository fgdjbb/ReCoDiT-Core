"""Compare a new run to the released evidence. Never called by inference.
Pass the working directory containing EV2 and study. Reports go to stdout.
"""
import argparse, csv, hashlib, json, gzip, math, sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TIMES=set('elapsed forward_new_s rss_kib EV1_reused_end_to_end_s forward_post_s official_s peak_GPU_MiB wall_sum total_s_at_row direct_s seconds compute_s whole_arm_rss_kib setup_s replay_s extra_s build_parent_s group_setup inference post eval_s prep_s sec'.split())
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(label,rel,n,status,detail=''):
    writer.writerow([label,rel,n,status,detail])
    count[label,status]+=1
def compare(label,rel,a,b):
    if not a.is_file() or not b.is_file():
        return emit(label,rel,0,'MISSING','fresh' if not a.is_file() else 'reference')
    if digest(a)==digest(b):return emit(label,rel,1,'exact')
    if a.suffix!='.csv':return emit(label,rel,0,'FAIL','file hash')
    left,right=rows(a),rows(b)
    if a.name in ['assignment.csv','assignment_ties.csv','tie_effects.csv']:
        right=[r for r in right if r.get('key',r.get('panel'))=='2_DINO_Bicycle_val']
    if len(left)!=len(right):return emit(label,rel,len(left),'FAIL','reference rows '+str(len(right)))
    if a.parent.name=='NativeEvaluation' and a.name.endswith('_AP.csv'):
        assert len(left)==1 and left[0]['new_including_train']=='5456' and left[0]['val_reused']=='0'
        for k in ['new_including_train','val_reused']:
            left[0].pop(k)
            right[0].pop(k)
    delta=0
    timed=set()
    for i,(x,y) in enumerate(zip(left,right)):
        if set(x)!=set(y):return emit(label,rel,i,'FAIL','columns')
        for k,v in x.items():
            if v==y[k]:continue
            if k in TIMES:
                timed.add(k)
                continue
            if a.name.startswith('modules') and 'DINO' in a.name and k in ['AP','APs','APm','APl','AP50','AP75']:
                diff=abs(float(v)-float(y[k]))
                if diff<=2e-14:
                    delta=max(delta,diff)
                    continue
            return emit(label,rel,i,'FAIL','row '+str(i)+' '+k+' '+str(v)[:64]+' vs '+str(y[k])[:64])
    detail='ignored timing/resource columns '+','.join(sorted(timed))
    if delta:detail+=' max absolute AP difference '+str(delta)
    emit(label,rel,len(left),'roundoff' if delta else 'data',detail)
def representative():
    receipts={}
    if args.receipts:
        for line in args.receipts.read_text().splitlines():
            h,p=line.split()
            assert p.startswith('FrozenOutputs/') and p.endswith('.npz') and Path(p).stem.isdigit()
            receipts[p]=h
    for f,n in [('DINO',240),('RT',246)]:
        table=rows(ref/'EV2'/(f+'_comparison.csv'))
        assert len(table)==n and len({x['path'] for x in table})==n
        for row in table:
            rel=row['path']
            a=work/'EV2'/rel
            assert row['sha256']==row['regenerated'] and row['equal']=='1'
            if not a.exists():
                if rel not in receipts:
                    emit(f,rel,0,'MISSING')
                    continue
                actual,method=receipts[rel],'receipt'
            elif row['excluding']=='timings':
                data=rows(a)
                for x in data:
                    x.pop('direct_s',None)
                    x.pop('seconds',None)
                actual=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
                method='data'
            else:actual,method=digest(a),'exact'
            emit(f,rel,1,method if actual==row['sha256'] else 'FAIL',actual)
def expanded():
    d=ref/'EV2'
    cells=list((d/'Certificates').glob('*/*/complete.json'))
    if len(cells)!=344:raise ValueError('Restore events and ledger first')
    paths=[]
    for c in cells:
        paths.extend(p for p in c.parent.iterdir() if p.name not in ('complete.json','time.csv'))
        paths.extend(c.parent.parent.glob('native.csv'))
    for group in ['Supports','Protocols','OfficialProtocolComparison','NativeEvaluation','ReferenceCatalogues']:
        paths.extend((d/group).glob('*'))
    for t in 'EXACT_REPLAY_LEDGER ADMISSION_UNCERTAINTY MEMBER_WITNESSES ORDER_WITNESSES JOINT_COMPETITION_WITNESSES TRANSFER_DECISION_RESULTS FIXED_REFERENCE_FAILURES CERTIFICATE_RESULTS MARGIN_COVERAGE PAIRWISE SELECTION'.split():
        paths.append(d/('EV2_'+t+'.csv'))
    paths.append(d/'EV2_SUPPORT_STATISTICS.csv')
    paths.append(d/'EV2_STANDARD_VS_R_PROTOCOL.csv')
    paths.append(d/'TransferDecisions/differing_certificates.csv')
    for name in ('fixed_best_summary.csv','fixed_best_witnesses.csv'):
        compare('expanded','TransferDecisions/'+name,work/'EV2/TransferDecisions'/name,d/name)
    for p in sorted(set(paths)):
        rel=p.relative_to(d)
        compare('expanded',rel,work/'EV2'/rel,p)
def study(group):
    d=ref/'study'
    patterns={'cascade':'qr/*.csv qr_next/*.csv qr_repeat/*.csv qr_scope/*.csv qr_next_scope/*.csv',
              'modules':'bridge*.csv mini*.csv modules*.csv',
              'bicycle':'assignment*.csv bike/*.csv tie_effects.csv'}
    for pattern in patterns[group].split():
        for p in sorted(d.glob(pattern)):
            rel=p.relative_to(d)
            if p.name in ('pairs.csv','review.csv'):continue
            compare(group,rel,work/'study/data'/rel,p)
    if group=='cascade':
        for key in ['qr','qr_next']:
            for name in ['pairs.csv','trajectory.csv']:
                p=d/key/(name+('.gz' if name.startswith('trajectory') else ''))
                compare(group,p.relative_to(d),work/'study/data'/(key+'_exact')/name,p)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('groups',nargs='+',choices=['representative','expanded','cascade','modules','bicycle'])
    parser.add_argument('--reference',type=Path,default=ROOT/'results')
    parser.add_argument('--receipts',type=Path,help='Optional SHA-256 log made before discarding fresh numbered prediction blocks')
    args=parser.parse_args()
    work,ref=args.work,args.reference
    count=Counter()
    writer=csv.writer(sys.stdout)
    writer.writerow(['group','path','units','result','detail'])
    for g in args.groups:
        if g=='representative':representative()
        elif g=='expanded':expanded()
        else:study(g)
    print(count,file=sys.stderr)
    if any(k in ('FAIL','MISSING') for _,k in count):sys.exit(1)
