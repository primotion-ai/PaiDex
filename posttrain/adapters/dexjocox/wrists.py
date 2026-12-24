from pathlib import Path
import av,numpy as np,os,concurrent.futures,json
root=Path(os.environ['DATA']);out=Path(os.environ['RGB'])/'wrist';out.mkdir(exist_ok=True)
files=sorted(root.glob('*/*/scene_*/wrist_*.mp4'))
assert len(files)==3150
def decode(p):
 key='_'.join(p.relative_to(root).parts[:-1])
 dest=out/(key+'_'+p.stem+'.npy')
 n=len(np.load(out.parent/(key+'.npy'),mmap_mode='r'))
 if dest.exists() and len(np.load(dest,mmap_mode='r'))==n:return n
 with av.open(str(p)) as c:
  c.streams.video[0].thread_count=1
  tmp=dest.with_suffix('.tmp')
  x=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(n,384,256))
  for i,f in enumerate(c.decode(video=0)):
   assert f.format.name=='yuv420p'
   x[i]=f.to_ndarray()
   if i==0:
    test=av.VideoFrame.from_ndarray(np.array(x[i]),format='yuv420p').to_ndarray(format='rgb24')
    assert np.array_equal(test,f.to_ndarray(format='rgb24')),p
  assert i+1==n,p
  del x
  tmp.rename(dest)
 return n
with concurrent.futures.ProcessPoolExecutor(18) as pool:
 total=0
 for i,n in enumerate(pool.map(decode,files),1):
  total+=n
  if i%100==0:print(i,total)
 print(i,total)
 assert total==1433953
