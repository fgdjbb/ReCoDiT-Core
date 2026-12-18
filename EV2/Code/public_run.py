"""Run inside a new extraction of the reconstruction candidate. No main-run predictions are used."""
from data import *
import requests,subprocess,shutil,argparse
from fetch_rt import URL
DINO='d84a491d41898b3befd8294d1cf2614661fc0953'
RT='0e359ab8821311d31108c3956111bf261a556056'
models={
 '0011':('https://huggingface.co/wdy413/DINO/resolve/1132611d793447e7768883e9403c120d29515cd5/checkpoint0011_4scale.pth','0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a'),
 '0033':('https://drive.usercontent.google.com/download?id=1AwUn5EebmmLBo7njjW_Ng1q9zDrqkNbB&export=download&confirm=t','dca4f546e27803b2b6670b24c4f1de7805d747ff3d55b6b09e9dda72e4bb941b'),
 'R18':(URL.format(18,3),'3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0'),
 'R34':(URL.format(34,4),'fb167e502ce47ad6959bfd691225c0ddf318f7c346ae419dc1ca4c218764b578')}
def ensure(url,p,digest=None):
 if not p.is_file():
  tmp=p.with_suffix('.transfer')
  with requests.get(url,stream=True,timeout=(60,150)) as r:
   r.raise_for_status()
   with tmp.open('wb') as out:
    for buf in r.iter_content(1024*256):out.write(buf)
  if digest:assert sha(tmp)==digest,(p,'different source bytes')
  tmp.replace(p)
 if digest:assert sha(p)==digest,(p,'wrong hash')
def setup(fam):
 for key in FAMS[fam]:
  url,h=models[key]
  ensure(url,Path('Models')/(('DINO_' if fam=='DINO' else '')+key+'.pth'),h)
 repo,commit=('IDEA-Research/DINO',DINO) if fam=='DINO' else ('lyuwenyu/RT-DETR',RT)
 p=Path('Models')/('dino.zip' if fam=='DINO' else 'rt.zip')
 ensure('https://codeload.github.com/'+repo+'/zip/'+commit,p)
 with ZipFile(p) as z:
  assert z.comment.decode().strip()==commit
  prefix=z.namelist()[0].split('/')[0]
  base=Path('Models')/('DINO-'+commit if fam=='DINO' else 'RT-DETR-main')
  # Verify all sources before extracting. GitHub may change the zip prefix.
  expected={row['path']:row['sha256'] for row in read(f'Assets/{fam}_sources.csv')}
  for rel,h in expected.items():
   assert '..' not in Path(rel).parts and not Path(rel).is_absolute()
   raw=z.read(prefix+'/'+rel)
   assert hashlib.sha256(raw).hexdigest()==h,rel
   dest=base/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('family',choices=['RT','DINO','both']);parser.add_argument('--all-cells',action='store_true')
 parser.add_argument('--sources-only',action='store_true')
 a=parser.parse_args()
 ip=os.environ.get('IP',sys.executable);py=sys.executable
 env=os.environ.copy()
 env.update(FRESH='1',EV1=str(ROOT),DINO_HOME=str(ROOT),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PATH=str(Path(ip).parent)+os.pathsep+env['PATH'])
 def call(*args):subprocess.run(list(map(str,args)),env=env,check=True)
 for name in ('Assets','Protocols','ReferenceCatalogues','Models','FrozenOutputs','NativeEvaluation','Supports','Runtime','Certificates','Pilot','OfficialProtocolComparison','AuthorVerification','ExactReplay','TransferDecisions','Reports','Figures'):Path(name).mkdir(exist_ok=True)
 families=FAMS if a.family=='both' else [a.family]
 for fam in families:setup(fam)
 if a.sources_only:return
 assert sha(DATA/'annotations_trainval2017.zip')=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
 assert sha(DATA/'val2017.zip')=='4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05'
 call(py,'Code/data.py')
 assert sha('EV2_FROZEN_SPLITS.csv')=='2d063883b298ef19a0860af6df86be12758ec31a471474bf7cd2769e810f9540'
 call(py,'Code/test_hybrid.py');call(py,'Code/gate.py')
 for fam in families:
  if fam=='DINO':call('bash','Code/build.sh')
  for code in FAMS[fam]:
   call(ip,'Code/freeze.py',code);call(py,'Code/native.py',code)
  call(py,'Code/panel.py',fam,*(() if a.all_cells else ('Car',)))
  for code in FAMS[fam]:
   for cat in CATS if a.all_cells else ('Car',):call(py,'Code/protocol.py',code,cat)
 import schedule
 for job in schedule.cells():
  fam,cat,k,dom,tag=job
  if fam not in families:continue
  if not a.all_cells and (cat!='Car' or k!=100 or tag!='val' or dom>697):continue
  call(py,'Code/experiment.py',*job)
  call(py,'Code/recheck.py',Path('Certificates')/schedule.name(job))
 call(py,'Code/decisions.py')
 if Path('Expected/representative.csv').exists():call(py,'Code/accept.py',*families)
if __name__=='__main__':main()
