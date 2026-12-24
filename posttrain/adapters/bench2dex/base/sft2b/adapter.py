import io,json
from bisect import bisect_right
from functools import lru_cache
import numpy as np,torch,h5py
from PIL import Image
from posttrain.adapters.bench2dex.base.sft2b.stats import O,ROWS,CS,delta,rot
from posttrain.adapters.bench2dex.base.src.prepare import DATA,CAMS
from posttrain.adapters.bench2dex.base.src.dataset import picture,instruction
from posttrain.data.collate import MultimodalCollator
from posttrain.adapters.bench2dex.base.sft2b.pretrain_norm import StepCodec
class Frames:
 def __init__(self,split):
  self.rows=[(i,r) for i,r in enumerate(ROWS) if r['split']==split];self.ends=np.cumsum([r['windows'] for _,r in self.rows]);self.codecs={r:StepCodec(r) for r in CS}
 def __len__(self):return int(self.ends[-1])
 @lru_cache(8)
 def nums(self,i):
  with np.load(O/'numeric'/f'{i}.npz') as z:return dict(z)
 @lru_cache(8)
 def file(self,path):return h5py.File(DATA/path,'r')
 def __getitem__(self,idx):
  pos=bisect_right(self.ends,idx);i,r=self.rows[pos];z=self.nums(i);t=z['starts'][idx-(self.ends[pos-1] if pos else 0)]
  raw=t+np.arange(32);ix=raw.clip(max=len(z['good'])-1);valid=np.logical_and.accumulate((raw==ix)&z['good'][ix]);dim=CS[r['robot']].mask;mask=valid[:,None]&dim
  f=self.file(r['path']);ims=[]
  for cam in CAMS:
   with Image.open(io.BytesIO(bytes(f['cameras/'+cam+'/rgb'][t]))) as im:ims.append(picture(im))
  codec=self.codecs[r['robot']];s=z['s'][t];a=codec.encode(z['a'][ix],s,mask)
  return dict(images=ims,state=torch.from_numpy(codec.state(s,dim)),action=torch.from_numpy(a),action_mask=torch.from_numpy(mask),subtask='',instruction=instruction(r['robot'],r['instruction']))
class Collate(MultimodalCollator):
 def __call__(self,samples):
  b=super().__call__(samples);g=b['conditioned']['image_grid_thw'];assert g.shape==(3*len(samples),3) and torch.all(g==g.new_tensor([1,16,16]))
  return b
