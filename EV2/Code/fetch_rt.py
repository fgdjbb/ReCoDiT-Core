import requests,sys,zipfile,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
URL='https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r{}vd_dec{}_6x_coco_from_paddle.pth'
def fetch(n):
 url=URL.format(n,3 if n==18 else 4)
 out=Path('Models/R%d.pth'%n)
 if out.exists():return
 with requests.get(url,headers={'Range':'bytes=0-0'},timeout=(45,90),stream=True) as r:
  print(n,r.status_code,r.headers.get('Content-Range'),r.headers.get('Content-Length'),flush=True)
  assert r.status_code==206
  size=int(r.headers['Content-Range'].split('/')[-1])
 parts=out.with_suffix('.chunks');parts.mkdir(exist_ok=True)
 chunk=2**21
 def part(a):
  b=min(size,a+chunk);p=parts/str(a)
  for j in range(12):
   x=a+(p.stat().st_size if p.exists() else 0)
   if x==b:return p
   try:
    with requests.get(url,headers={'Range':f'bytes={x}-{b-1}'},timeout=(50,100),stream=True) as r:
     assert r.status_code==206 and r.headers['Content-Range']==f'bytes {x}-{b-1}/{size}',(r.status_code,r.headers.get('Content-Range'))
     with p.open('ab') as f:
      for v in r.iter_content(32768):f.write(v)
    assert p.stat().st_size==b-a
    print(n,a,'OK',flush=True);return p
   except Exception as e:print(n,a,type(e).__name__,str(e)[:36],flush=True);time.sleep(min(60,2**j))
  raise RuntimeError(a)
 with ThreadPoolExecutor(6) as pool, out.with_suffix('.new').open('wb') as f:
  for p in pool.map(part,range(0,size,chunk)):f.write(p.read_bytes())
 with zipfile.ZipFile(out.with_suffix('.new')) as z:assert z.testzip() is None
 out.with_suffix('.new').replace(out)
 print(n,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':fetch(int(sys.argv[1]))
