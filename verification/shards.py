"""Verify stored R values and per-block extrema against the large-run receipts."""
import csv, hashlib, json, re, struct, sys, zipfile
from pathlib import Path
from multiprocessing import Pool
from fractions import Fraction

def check(data, row):
    assert len(data)==int(row['bytes']) and hashlib.sha256(data).hexdigest()==row['sha256']
    i=0
    for j in range(int(row['start']),int(row['stop'])):
        a,b=struct.unpack_from('>HH',data,i)
        i+=4
        n=int.from_bytes(data[i:i+a],'big')
        d=int.from_bytes(data[i+a:i+a+b],'big')
        assert a and b and d and 0<=n<=100*d
        i+=a+b
        if j==int(row['start']) or n*lo[1]<lo[0]*d:lo=n,d,j
        if j==int(row['start']) or n*hi[1]>hi[0]*d:hi=n,d,j
    assert i==len(data)
    for t,k in [(lo,'min'),(hi,'max')]:
        assert Fraction(*t[:2])==Fraction(row[k+'_R']) and t[2]==int(row['arg'+k])
    return int(row['stop'])-int(row['start'])

def verify(task):
    file,rows=task
    count=0
    with zipfile.ZipFile(file) as z:
        for name in z.namelist():
            if name.endswith('.bin'):
                f,a,start=name[:-4].split('/')
                key=f,a,int(start)
                count+=check(z.read(name), rows[key])
    return count

if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    root=Path(sys.argv[1])
    with (Path(__file__).resolve().parents[1]/'results/EV2/ExactReplay/LARGE_SHARDS.csv').open() as s:
        rows={(r['family'],r['arm'],int(r['start'])):r for r in csv.DictReader(s)}
    assert set(rows)=={(f,a,i) for f in ['DINO','RT'] for a in ['SS','SX','XS','XX'] for i in range(0,1149017,2048)}
    tasks=[];seen=set()
    for file in sorted(root.glob('shards-*.zip')):
        group={}
        with zipfile.ZipFile(file) as z:
            for name in z.namelist():
                if name.endswith('.bin'):
                    f,a,start=name[:-4].split('/')
                    key=f,a,int(start)
                    assert key not in seen
                    seen.add(key)
                    group[key]=rows[key]
        tasks.append((file,group))
    assert seen==set(rows)
    with Pool(4) as p:total=sum(p.map(verify,tasks))
    assert total==8*1149017
    print(len(rows),'blocks,',total,'stored rational AP values, all hashes and block extrema agree')
