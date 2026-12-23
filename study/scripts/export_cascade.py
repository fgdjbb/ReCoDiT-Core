"""Rebuild exact per-choice values for the existing two panels. Run after qr_eval and qr_repeat."""
import csv, hashlib, sys
from pathlib import Path
import qr_eval
from detr_eval import General, sliced, read, write, score, subs, optstr

def main(offset):
    assert offset in (0,256)
    key='qr_next' if offset else 'qr'
    folder=Path('data')/key
    out=Path('data')/(key+'_exact')
    out.mkdir(exist_ok=True)
    qr_eval.outdir=out
    files,keep=qr_eval.forward(offset=offset)
    assert [r['sha256'] for r in read(out/'native.csv')]==[r['sha256'] for r in read(folder/'native.csv')]
    rows=read(folder/'arms.csv')
    panels={x['cat']:x for x in read(folder/'panels.csv')}
    choices=list(subs())
    assert len(choices)==697
    pairs=[]
    with (out/'trajectory.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['cat','K','arm','z','S','Y0_R','AP_R','gain'])
        last=None
        for item in rows:
            cat,k,arm=item['cat'],int(item['K']),item['arm']
            if cat!=last:
                last=cat
                cut=sliced(files,keep,cat,'dev')['stat']['cut']
                d=sliced(files,keep,cat,'val',cut)
                assert hashlib.sha256(d['pairs'].tobytes()).hexdigest()==panels[cat]['support_sha']
                for j,(i,sa,sb,xa,xb,s_gt,x_gt) in enumerate(d['pairs']):
                    pairs.append(dict(cat=cat,pair=j,index=i,image=d['ids'][i],s_A=sa,s_B=sb,x_A=xa,x_B=xb,s_gt=s_gt,x_gt=x_gt))
            base=score(d['ovs'][0],-d['sc'][0],k)
            assert float(base)==float(item['Y0'])
            engine=General(d,k,arm)
            values=[engine.run(s) for s in choices]
            assert hashlib.sha256('|'.join(map(str,values)).encode()).hexdigest()==item['digest']
            for z,y in enumerate(values):writer.writerow([cat,k,arm,z,optstr(choices[z]),base,y,float(y-base)])
            print(key,cat,k,arm,'digest matched',flush=True)
    write(out/'pairs.csv',pairs)
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    main(int(sys.argv[1]))
