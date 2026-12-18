from data import *
import time,subprocess,shutil
cats=list(CATS);core=cats[:3]
def cells():
 for f,group,domains in [('DINO',cats,[37]),('DINO',core,[697]),('RT',core,[37,697]),('DINO',cats[3:],[697])]:
  for dom in domains:
   for cat in group:yield (f,cat,100,dom,'val')
 for split in [core,cats[3:]]:
  for dom in [37,697]:
   for f in FAMS:
    for cat in split:
     if f=='RT' and split==cats[3:]:yield (f,cat,100,dom,'val')
     yield (f,cat,20,dom,'val')
 for dom in [37,697]:
  for f in FAMS:yield (f,'Car',100,dom,'unseen')
 for f in FAMS:yield (f,'Car',100,1149017,'val')
def name(job):
 f,cat,k,dom,panel=job
 return f'{f}_{panel}_{cat.replace(" ","-")}_{k}_{dom}'
def done(job):
 base=Path('Certificates')/name(job)
 return (base/'unavailable').exists() or len(list(base.glob('*/complete.json')))==4
def ready(job):
 f,cat,k,dom,panel=job
 return Path(f'Supports/{f}_{panel}_{cat}_stats.csv').exists()
def run():
 jobs=list(cells());assert len(set(jobs))==len(jobs)==86
 save('Runtime/queue.csv',[dict(job=name(x),order=i) for i,x in enumerate(jobs)])
 procs={};initial=jobs[0]
 while True:
  if Path('Runtime/STOP').exists():raise SystemExit('STOP')
  if time.time()-int(Path('Runtime/start.epoch').read_text())>84200:return
  for job,p in list(procs.items()):
   if p.poll() is not None:
    if p.returncode or not done(job):raise RuntimeError((job,p.returncode))
    print('completed',job,time.ctime(),flush=True);del procs[job]
  todo=[x for x in jobs if not done(x) and x not in procs]
  if not (todo or procs):break
  mem=int(Path('/sys/fs/cgroup/memory.stat').read_text().split()[1])/2**30
  if shutil.disk_usage('.').free<5*2**30:raise SystemExit('disk reserve')
  if len(procs)<int(os.getenv('WORKERS','6')) and mem<65:
   valid=[x for x in todo if ready(x) and (x!=initial or '--initial' in sys.argv)]
   if valid:
    job=valid[0];path=Path('Runtime')/(name(job)+'.log')
    print('start',job,time.ctime(),mem,flush=True)
    with path.open('a') as log:
     procs[job]=subprocess.Popen([sys.executable,'-u','Code/experiment.py',*map(str,job)],stdout=log,stderr=subprocess.STDOUT)
  time.sleep(5)
if __name__=='__main__':run()
