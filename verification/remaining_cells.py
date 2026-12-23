"""Expand a running or completed 'public_run.py both' using the same EV2 entry points.
Run from the writable EV2 directory. Each extra cell has one writer. Use an
empty tree for a new study. The coordinator never loads archived outputs.
"""
import os, time, sys, subprocess, pathlib, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path('Code').resolve()))
import schedule
from data import CATS, FAMS
if not __debug__:raise SystemExit('Enable assertions')
if __name__=='__main__':
    workers=int(sys.argv[1])
    root=Path('Runtime/extra')
    root.mkdir(exist_ok=True,parents=True)
    def call(name,cmd):
        print(time.ctime(),name,flush=True)
        with (root/(name+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u']+list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,check=True)
    def cell(job):
        name=schedule.name(job)
        if not schedule.done(job): call(name,['Code/experiment.py',*job])
        call('check_'+name,['Code/recheck.py',Path('Certificates')/name])
    def family(fam):
        # Car supports are made by the representative driver.
        marker=Path('Supports')/(fam+'_unseen_Car_stats.csv')
        print('waiting for',marker,flush=True)
        while not marker.exists():
            if Path('Runtime/STOP').exists():raise RuntimeError('STOP')
            time.sleep(10)
        cats=list(CATS)[1:]
        call('supports_'+fam,['Code/panel.py',fam,*cats])
        jobs=[x for x in schedule.cells() if x[0]==fam and not(x[1]=='Car' and x[2]==100 and x[3]<=697 and x[4]=='val')]
        assert len(jobs)==41
        futures=[pool.submit(cell,x) for x in sorted(jobs,key=lambda j:(j[3]!=697,j[2]!=100))]
        for cat in cats:
            for code in FAMS[fam]:
                futures.append(pool.submit(call,code+'_'+cat,['Code/protocol.py',code,cat]))
        for f in futures:f.result()
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(2) as families:
        list(families.map(family,FAMS))
    print('Extra cells complete. When both jobs finish, rerun python Code/decisions.py.')
