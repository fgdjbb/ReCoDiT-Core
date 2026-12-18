"""Download the specified public DINO weights. Retain byte ranges for resumability."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep,monotonic
import requests, hashlib, sys, zipfile, os
IDS={'0011':('1eeAHgu-fzp28PGdIjeLe-pzGPMG2r2G_',561773961),'0033':('1AwUn5EebmmLBo7njjW_Ng1q9zDrqkNbB',561774217)}
def fetch(code):
 ident,size=IDS[code]
 output=Path('Models')/('DINO_'+code+'.pth')
 chunks=output.with_suffix('.parts')
 chunks.mkdir(exist_ok=True,parents=True)
 url='https://drive.usercontent.google.com/download?id='+ident+'&export=download&confirm=t'
 def part(p):
  end=min(p+8*1024*1024,size)
  dest=chunks/str(p)
  for attempt in range(14):
   start=p+(dest.stat().st_size if dest.exists() else 0)
   if start==end:return dest
   try:
    with requests.get(url,stream=True,headers={'Range':f'bytes={start}-{end-1}'},timeout=(75,95)) as r:
     r.raise_for_status()
     assert r.headers['Content-Range']==f'bytes {start}-{end-1}/{size}'
     with dest.open('ab') as out:
      for block in r.iter_content(65536):out.write(block)
    if dest.stat().st_size==end-p:
     print(code,p,'complete',round(monotonic()-t,1),flush=True);return dest
   except Exception as e: print(code,p,type(e).__name__,flush=True);sleep(min(90,2**attempt))
  raise RuntimeError((code,p))
 t=monotonic()
 with ThreadPoolExecutor(int(os.getenv('EV1_DOWNLOAD_WORKERS','8'))) as pool:
  parts=list(pool.map(part,range(0,size,8*1024*1024)))
 with output.open('wb') as f:
  for file in parts:f.write(file.read_bytes())
 assert output.stat().st_size==size
 with zipfile.ZipFile(output) as z:assert z.testzip() is None
 with output.open('rb') as f:print(output,hashlib.file_digest(f,'sha256').hexdigest())
if __name__=='__main__':
 for code in sys.argv[1:]:fetch(code)
