import math
import os,json,numpy as np,torch
from .codec_io import codec
from PIL import Image
from pathlib import Path
from posttrain.adapters.dexjocox.dex import target
from functools import lru_cache
@lru_cache(80)
def frames(key):return np.load(Path(os.environ['RGB'])/(key+'.npy'),mmap_mode='r')
def views(e,i):
 import av
 ims=[Image.fromarray(frames(e['key'])[i])]
 for side in (['right','left'] if e['task'].startswith('bimanual') else ['right']):
  yuv=frames('wrist/'+e['key']+'_wrist_'+side)[i]
  f=av.VideoFrame.from_ndarray(np.array(yuv),format='yuv420p')
  ims.append(Image.fromarray(f.to_ndarray(format='rgb24')))
 if len(ims)==2:ims.append(Image.new("RGB",(256,256)))
 return ims
class Batches(torch.utils.data.Dataset):
 def __init__(self,rank,train=True,world=1,batch=1,steps=1):
  if not 0 <= rank < world or min(batch,steps) < 1:raise ValueError("Invalid batch layout")
  self.world,self.batch,self.steps=world,batch,steps
  self.rank=rank;self.train=train
  self.rows=json.load(open(Path(os.environ['PAIDEX_CACHE'])/'index.json'))
  self.groups=[]
  for i in range(0,2100,50):
   g=[e for e in self.rows[i:i+50] if e['train']==train]
   assert len(g) in ((47,48) if train else (2,3))
   self.groups.append((g,np.cumsum([e['n'] for e in g])))
  self.S,self.A,self.M,self.x,self.y=[np.load(Path(os.environ['PAIDEX_CACHE'])/(k+'.npy'),mmap_mode='r') for k in ['S','A','M','anchors','goals']]
  self.scales=codec(Path(os.environ['PAIDEX_CACHE'])/'codec.json')[1]
  self.coll=None
 def sample(self,e,i):
  k=e['start']+i;n=min(32,e['n']-i);sl=slice(k,k+n)
  mask=np.zeros((32,62),bool);mask[:n,:62]=self.M[sl].reshape(n,62)
  a=np.zeros((32,62),'f');b=a[:n,:62].reshape(n,2,31);b[:]=self.A[sl]
  x=self.x[k];y=self.y[sl]
  delta=target(x[:,:3],x[:,3:].reshape(2,3,3),y[:,:,:3],y[:,:,3:].reshape(n,2,3,3))
  b[:,:,:9]=np.clip(delta/self.scales[e["hand"]][:n],-2,2)
  a[~mask]=0
  return self.S[k].reshape(62),a,mask
 def __reduce__(self):return (Batches,(self.rank,self.train,self.world,self.batch,self.steps))
 @lru_cache(128)
 def deck(self,group,epoch):
  n=self.groups[group][1][-1]
  return np.random.default_rng([42,int(group),int(epoch),103]).permutation(n)
 def pick(self,pos):
  total=self.world*self.batch
  groups=len(self.groups)
  period=groups//math.gcd(total,groups)
  step,slot=divmod(pos,total)
  block,within=divmod(step,period)
  order=np.random.default_rng([42,block,101]).permutation(groups)
  indices=np.arange(within*total,(within+1)*total)
  np.random.default_rng([42,step,102]).shuffle(indices)
  cycle=block*(period*total//groups)+int(indices[slot]//groups)
  group=int(order[indices[slot]%groups])
  epoch,offset=divmod(cycle,int(self.groups[group][1][-1]))
  return group,int(self.deck(group,epoch)[offset])
 def __len__(self):return self.steps
 def __getitem__(self,step):
  if self.coll is None:
   from posttrain.adapters.dexjocox.policy import collator
   self.coll=collator()
  samples=[];batch=[];ids=[]
  for j in range(self.batch):
   pos=(step*self.world+self.rank)*self.batch+j
   group,z=self.pick(pos)
   g,c=self.groups[group];idx=c.searchsorted(z,side='right')
   e=g[idx];i=z-(c[idx-1] if idx else 0)
   batch.append(self.sample(e,i));ids.append(group)
   samples.append(dict(images=views(e,i),instruction=e['text']))
  return self.collate_examples(ids,batch,samples)
 def collate_examples(self,ids,batch,samples):
  from posttrain.adapters.dexjocox.native import DIMS
  assert all(self.groups[g][0][0]['hand']==list(DIMS)[g%7] for g in ids)
  ids,batch,samples=map(list,zip(*sorted(zip(ids,batch,samples),key=lambda v:v[0]%7)))
  inputs=dict(self.coll.encode(samples,'conditioned'))
  grid=inputs['image_grid_thw']
  assert grid.shape==(sum(len(x['images']) for x in samples),3) and (grid==torch.tensor([1,16,16])).all(),grid
  state,a,mask=[torch.from_numpy(np.stack(v)) for v in zip(*batch)]
  return inputs,state,a,mask,torch.tensor(ids)
if __name__=='__main__':
 for train in [True,False]:
  ds=Batches(0,train);n=0
  for g,c in ds.groups:
   for e in g:
    n+=e['n']
    for i in [0,e['n']-1]:
     s,a,m=ds.sample(e,i);assert np.isfinite(a).all() and np.isfinite(s).all() and not a[~m].any()
     assert m[:,31:40].all(-1).sum()==min(32,e['n']-i)
     assert m[0,:9].all()==e['task'].startswith('bimanual')
  print(train,n)

