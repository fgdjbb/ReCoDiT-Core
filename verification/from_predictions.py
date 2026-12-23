"""Stage the released COCO arrays for a CPU run after rebuilding the splits.
Usage from the release root: python verification/from_predictions.py /path/to/run/EV2
"""
import sys,hashlib,csv,shutil
from pathlib import Path

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stage(root):
    source=Path(__file__).resolve().parents[1]/'results/EV2'
    if root==source or root==source.parents[1]/'EV2':raise ValueError('Use a fresh EV2 working copy')
    for name in ['EV2_FROZEN_SPLITS.csv','EV2_IMAGE_COVERAGE_AUDIT.csv']:
        assert digest(root/name)==digest(source/name)
    files=[]
    for model in ['0011','0033','R18','R34']:
        index=Path('Assets')/('index_'+model+'.csv')
        files.append(index)
        for x in csv.DictReader((source/index).open()):
            assert x['name'] in ['scores.npy','boxes.npy','joint.npz']
            rel=Path('FrozenOutputs')/model/x['name']
            assert digest(source/rel)==x['sha256']
            files.append(rel)
    assert len(files)==16
    for rel in files:
        to=root/rel
        to.parent.mkdir(parents=True,exist_ok=True)
        if to.exists():assert digest(to)==digest(source/rel)
        else:shutil.copyfile(source/rel,to)
    for d in 'Runtime Pilot Certificates Supports Protocols NativeEvaluation OfficialProtocolComparison'.split():
        (root/d).mkdir(exist_ok=True)
    print('Staged',len(files),'released files for cached evaluation')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    stage(Path(sys.argv[1]).resolve())
