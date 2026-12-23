"""Recompute every 32-batch AP from the working EV2 arrays with the original
study Simple evaluator. Compare the released binary fractions by integer
cross-products. Linux fork. Start a new log directory for each set of inputs.
"""
import argparse, csv, hashlib, json, multiprocessing as mp, os, sys, time, zipfile
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study/scripts'))
import million as m

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def block(t):
    start,stop=int(t['start']),int(t['stop'])
    t0=time.perf_counter()
    values=[]
    for z in range(start,stop):
        if z%256==0:m.check()
        y=engine.run(options[z])
        if not lower<=y<=upper:raise ArithmeticError((family,arm,z,'outside certificate',str(y)))
        values.append(y)
    with zipfile.ZipFile(archives[start]) as f:
        buf=f.read(f'{family}/{arm}/{start:07d}.bin')
    assert hashlib.sha256(buf).hexdigest()==t['sha256'] and len(buf)==int(t['bytes'])
    for z,(y,nd) in enumerate(zip(values,m.decode(buf),strict=True),start):
        if not m.eq(y,nd):raise ArithmeticError((family,arm,z,str(y),str(Q(*nd))))
    assert Q(t['min_R'])==min(values)==values[int(t['argmin'])-start]
    assert Q(t['max_R'])==max(values)==values[int(t['argmax'])-start]
    return [start,stop,len(values),t['sha256'],round(time.perf_counter()-t0,5),signature]

def run():
    global family,arm,options,archives,engine,lower,upper,signature
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('logs',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--family',choices=['DINO','RT','both'],default='both')
    a=p.parse_args()
    if 'EV2_ROOT' not in os.environ:p.error('Export EV2_ROOT for the fresh working directory')
    a.logs.mkdir(exist_ok=True,parents=True)
    catalog=ROOT/'results/EV2/ExactReplay/LARGE_SHARDS.csv'
    assets=m.read(ROOT/'verification/assets.csv')
    options=list(m.subs(32,6))
    assert len(options)==1149017
    for family in ['RT','DINO'] if a.family=='both' else [a.family]:
        data=m.load(2,family,'Car','val')
        files=[m.EV2/'EV2_FROZEN_SPLITS.csv',m.EV2/'Assets/val_ordinary_input.json',catalog,Path(__file__)]
        files.extend(m.EV2/'FrozenOutputs'/c/x for c in m.MODELS[family] for x in ['scores.npy','boxes.npy'])
        files.extend(sorted((ROOT/'study/scripts').glob('*.py')))
        inputs=''.join(sha(f) for f in files)
        for arm in m.ARMS:
            t0=time.perf_counter()
            ep=m.hist(2,family,'val','Car',100,1149017)/arm/'endpoints.csv'
            ends=m.read(ep)
            lower=max(Q(x['L']) for x in ends)
            upper=min(Q(x['U']) for x in ends)
            signature=hashlib.sha256((inputs+sha(ep)+family+arm).encode()).hexdigest()
            records={int(x['start']):x for x in m.read(catalog) if x['family']==family and x['arm']==arm}
            assert sorted(records)==list(range(0,len(options),2048))
            archives={}
            for item in assets:
                if not item['name'].startswith('shards-'+family+'-'+arm+'-'):continue
                path=a.cache/item['name']
                assert sha(path)==item['sha256']
                with zipfile.ZipFile(path) as z:
                    for name in z.namelist():
                        if name.endswith('.bin'):
                            k=int(Path(name).stem)
                            assert k not in archives
                            archives[k]=path
            assert archives.keys()==records.keys()
            output=a.logs/(family+'_'+arm+'.csv')
            done=set()
            for r in m.read(output) if output.is_file() else []:
                k=int(r['start'])
                assert k not in done and r['inputs']==signature
                assert records[k]['sha256']==r['sha256'] and int(r['stop'])==int(records[k]['stop'])
                assert int(r['tested'])==int(r['stop'])-k
                done.add(k)
            todo=[x for k,x in sorted(records.items()) if k not in done]
            print(time.ctime(),family,arm,'blocks remaining',len(todo),flush=True)
            if not todo:continue
            engine=m.Simple(data,100,arm,32)
            with output.open('a',newline='') as f,mp.get_context('fork').Pool(a.workers) as pool:
                w=csv.writer(f)
                if output.stat().st_size==0:w.writerow('start stop tested sha256 elapsed_s inputs'.split())
                for row in pool.imap_unordered(block,todo):
                    w.writerow(row)
                    f.flush()
                    done.add(row[0])
                    if len(done)%50==0:print(time.ctime(),family,arm,len(done),flush=True)
            assert len(done)==562
            print(time.ctime(),family,arm,'1149017 exact matches in',time.perf_counter()-t0,flush=True)
            engine=None
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    run()
