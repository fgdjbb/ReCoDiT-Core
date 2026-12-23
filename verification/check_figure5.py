"""Regenerate figure values from archived ReCoDiT outputs and COCO val2017."""
from pathlib import Path
import csv, hashlib, json, os, zipfile
import numpy as np

if not __debug__:raise SystemExit('Enable assertions')
EV2 = Path(os.environ.get('EV2_ROOT',Path(__file__).resolve().parents[1]/'results/EV2'))
COCO = Path(os.environ['COCO2017'])

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def corners(b, wh):
    b = b.astype(float) * np.tile(wh, 2)
    return np.column_stack([b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2])

def bike(image,wh,raw):
    splits = rows(EV2/'EV2_FROZEN_SPLITS.csv')
    val = {int(r['image']):j for j,r in enumerate(splits) if r['split']=='val'}
    j = val[image]
    assert splits[j]['sha256']==hashlib.sha256(raw).hexdigest()
    boxes = corners(np.load(EV2/'FrozenOutputs/R18/boxes.npy',mmap_mode='r')[j],wh)
    with np.load(EV2/'Certificates/RT_val_Motorcycle_100_697/XS/audit.npz') as ev:
        ids = ev['images'].tolist()
    eligible = [val[i] for i in ids]
    loc = ids.index(image)
    pairs = [t for t in rows(EV2/'Supports/RT_val_Motorcycle_pairs.csv') if int(t['image'])==image]
    assert [(int(t['p_x']),int(t['z_s'])) for t in pairs]==[(163,33),(298,270)]
    # Zero-based keys, with roster and slot breaking ties, as in the protected anchor.
    sources = []
    for bank in ['R18','R34']:
        sc = np.load(EV2/f'FrozenOutputs/{bank}/scores.npy',mmap_mode='r')[4]
        anchors = sc[eligible].ravel()
        base = np.argsort(np.argsort(-anchors,kind='stable')).reshape(-1,300)[loc]
        assert all(t['split']!='val' for t in splits[200:456])
        refs = sc[200:456].reshape(16,-1)
        diffs = np.stack([(v[:,None]>sc[j]).sum(axis=0) for v in refs])
        sources.append((base,diffs))
    def keys(add):
        a,b = [r+h[add].sum(axis=0) for r,h in sources]
        for t in pairs:
            a[int(t['p_x'])]=b[int(t['z_s'])]
        return a
    return boxes,keys

def verify(coco,image,cat,arm,z,enter,leave,gtid,threshold):
    meta = next(a for a in coco['images'] if a['id']==image)
    wh = [meta['width'],meta['height']]
    with zipfile.ZipFile(COCO/'val2017.zip') as archive:
        raw = archive.read('val2017/'+meta['file_name'])
    boxes,keys = bike(image,wh,raw)
    base = EV2/'Certificates/RT_val_Motorcycle_100_697/XS'
    witness = rows(base/'witness.csv')
    catalogue = rows(base/'exact.csv')
    assert meta['license']==4
    ann = sorted((a for a in coco['annotations'] if a['image_id']==image and a['category_id']==cat),key=lambda a:a['id'])
    assert not any(a['iscrowd'] or a.get('ignore') for a in ann)
    gids = [a['id'] for a in ann]
    target = gids.index(gtid)
    gt = np.array([a['bbox'] for a in ann],dtype=float)
    gt[:,2:] += gt[:,:2]
    inter = np.maximum(0,np.minimum(boxes[:,None,2:],gt[:,2:])-np.maximum(boxes[:,None,:2],gt[:,:2])).prod(axis=-1)
    iou = inter / ((boxes[:,2:]-boxes[:,:2]).prod(axis=1)[:,None]+(gt[:,2:]-gt[:,:2]).prod(axis=1)-inter)
    stats = {}
    for choice in (0,z):
        record = catalogue[choice]
        assert int(record['z'])==choice
        batches = [int(s) for s in record['batches'].split('|') if s]
        order = np.argsort(keys(batches),kind='stable').tolist()
        positions = {s:order.index(s)+1 for s in (leave,enter)}
        for s,rank in positions.items():
            w, = [t for t in witness if int(t['image'])==image and int(t['slot'])==s]
            side = 'in' if rank<=100 else 'out'
            assert int(w['z_'+side])==choice and int(w['position_'+side])==rank
        event, = [t for t in rows(base/'orders.csv') if int(t['image'])==image and int(t['z'])==choice and str(enter) in t['order'].split()]
        component = list(map(int,event['order'].split()))
        assert [s for s in order if s in component]==component
        assert [s for s in order[:100] if s in component]==component[:int(event['kept'])]
        for k,tau in enumerate(np.linspace(.5,.95,10)):
            free = set(range(len(gids)))
            matches = {}
            for s in order[:100]:
                possible = [i for i in free if iou[s,i]>=tau]
                if possible:
                    winner = max(possible,key=lambda i:(iou[s,i],i))
                    free.remove(winner)
                    matches[s]=gids[winner]
            assert [s for s in component if s in matches]==list(map(int,event['tp_slots_by_iou'].split('|')[k].split()))
            if abs(tau-threshold)<1e-9:
                assert (gtid in matches.values())==(choice==z)
                assert matches.get(enter)==(gtid if choice==z else None) and leave not in matches
                stats[choice]=dict(batches=batches,positions=positions,matches=matches)
    assert component[-1]==enter and all(iou[s,target]<threshold for s in component[:-1])
    return dict(image=image,wh=wh,license=meta['license'],sha256=hashlib.sha256(raw).hexdigest(),
                arm=arm,category=cat,choice=z,enter=enter,leave=leave,gt_id=gtid,gt=gt[target].tolist(),threshold=threshold,
                states=stats,order=component,iou={s:float(iou[s,target]) for s in component},
                boxes={s:boxes[s].tolist() for s in component+[leave]})

if __name__=='__main__':
    with zipfile.ZipFile(COCO/'annotations_trainval2017.zip') as a:
        coco = json.loads(a.read('annotations/instances_val2017.json'))
    data=verify(coco,524108,4,'XS',12,298,231,153519,.70)
    assert data['states'][0]['positions']=={231:100,298:102}
    assert data['states'][12]['positions']=={231:101,298:100}
    assert round(data['iou'][225],4)==.6990 and round(data['iou'][298],4)==.7491
    print(data['image'],data['states'],data['iou'])
