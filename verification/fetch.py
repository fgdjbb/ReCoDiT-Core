"""Download or read locally cached, SHA-pinned numerical release assets."""
import argparse, csv, hashlib, io, os, time, urllib.request, zipfile
from pathlib import Path
from itertools import groupby
from collections import defaultdict

HERE=Path(__file__).resolve().parent
URL='https://github.com/fgdjbb/ReCoDiT-Core/releases/download/v1.4.0/'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def obtain(path,sha,offline):
    if path.is_file():
        if digest(path)!=sha:raise ValueError(f'Hash mismatch for {path}')
        return
    if offline:raise FileNotFoundError(path)
    temp=path.with_suffix('.download')
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL+path.name,timeout=180) as inp,temp.open('wb') as f:
                while block:=inp.read(1024*1024):f.write(block)
            if digest(temp)!=sha:raise ValueError(f'Hash mismatch for {path}')
            temp.replace(path)
            return
        except OSError:
            if attempt==4:raise
            time.sleep(2**attempt)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group',choices=['ledger','events','events1','predictions','scores1','shards'])
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--output',type=Path,default=HERE.parent)
    args=ap.parse_args()
    assets={x['name']:x['sha256'] for x in read(HERE/'assets.csv') if x['group']==args.group}
    args.cache.mkdir(exist_ok=True,parents=True)
    for name,sha in assets.items():
        assert Path(name).name==name
        obtain(args.cache/name,sha,args.offline)
    assert assets
    if args.group=='shards':
        print('Run python verification/shards.py',args.cache)
        return
    records=read(HERE/(args.group+'.csv'))
    assert set(assets)=={r['zip'] for r in records}
    count=0
    for rel,group in groupby(records,key=lambda x:x['path']):
        path=(args.output/rel).resolve()
        assert path.is_relative_to((args.output/'results').resolve())
        chunks=list(group)
        if path.exists():
            if digest(path)!=chunks[0]['sha256']:raise FileExistsError(path)
            continue
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(path.suffix+'.partial')
        with tmp.open('wb') as f:
            for r in chunks:
                with zipfile.ZipFile(args.cache/r['zip']) as z:buf=z.read(r['entry'])
                assert f.tell()==int(r['offset']) and hashlib.sha256(buf).hexdigest()==r['chunk_sha256']
                f.write(buf)
        assert tmp.stat().st_size==int(chunks[0]['bytes']) and digest(tmp)==chunks[0]['sha256']
        tmp.replace(path)
        count+=1
    print(args.group,len(assets),'archives verified,',count,'files restored')
if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    main()
