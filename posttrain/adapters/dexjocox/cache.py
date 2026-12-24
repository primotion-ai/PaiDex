from pathlib import Path
import os,av,numpy as np,concurrent.futures
root=Path(os.environ['DATA']);out=Path(os.environ['RGB']);out.mkdir(exist_ok=True)
files=sorted(root.glob('*/*/scene_*/front.mp4'))
assert len(files)==2100
def decode(p):
 dest=out/('_'.join(p.relative_to(root).parts[:-1])+'.npy')
 n=len(np.load(p.with_name('native.npz'))['timestamp'])
 if dest.exists() and len(np.load(dest,mmap_mode='r'))==n:return n
 with av.open(str(p)) as c:
  c.streams.video[0].thread_count=1
  tmp=dest.with_suffix('.tmp')
  x=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(n,256,256,3))
  for i,f in enumerate(c.decode(video=0)):x[i]=f.to_ndarray(format='rgb24')
  assert i+1==n,p
  del x
  tmp.rename(dest)
 return n
with concurrent.futures.ThreadPoolExecutor(12) as pool:
 total=0
 for i,n in enumerate(pool.map(decode,files),1):
  total+=n
  if i%100==0:print(i,total)
 assert total==933865
