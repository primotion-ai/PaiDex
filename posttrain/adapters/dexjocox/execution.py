from posttrain.adapters.dexjocox.slots import state_order
"""Native right/left [2,31] measurements and [2,28] commands. Replan against live TCP."""
from posttrain.adapters.dexjocox.dex import *
from posttrain.adapters.dexjocox.codec_io import codec as load_codec
class Execution:
 def __init__(self,hand,task,contract,codec=Path(__file__).with_name('codec.json'),replan=16,steps=5):
  self.stats,self.scales,self.rules=load_codec(codec)
  self.h=hand;self.task=task;self.d=contract;self.C,self.o=camera(contract)
  self.instruction=prompt(task,hand,contract);self.replan=replan;self.steps=steps
  self.sides=[(1,'right')]+([(0,'left')] if task.startswith('bimanual') else [])
  assert 1<=replan<=32 and steps>0
 def inputs(self,s):
  state=np.zeros((2,31),'f');mask=np.zeros((32,62),bool)
  self.anchors={}
  for b,name in self.sides:
   row=s[1-b];st=self.stats[self.h,b];fixed,_=self.rules[self.h,b,self.task]
   p=self.C@(row[:3]-self.o);r=self.C@rot(row[3:7]);self.anchors[b]=(p,r)
   n=st[2][1].shape[0]
   state[b]=state_vec(p,r,row[7:7+n],st)
   j=b*31;mask[:,j:j+9+len(fixed)]=True
   if fixed.any():
    mask[:,j+9+np.flatnonzero(fixed)]=False
    if n==len(fixed):state[b,9+np.flatnonzero(fixed[state_order(self.h,b)])]=0
  return state.flatten(),mask
 def command(self,z,i,current,clip=True):
  assert i<self.replan
  out=np.zeros((2,28));lim=self.d['native_cartesian_bounds']
  for b,name in self.sides:
   x=z[i,b*31:b*31+31];p,r=self.anchors[b];now=current[1-b]
   w=x[:9]*self.scales[self.h][i,b]
   P=self.C.T@(p+w[:3])+self.o
   R=self.C.T@r@unsix(w[3:]+six(I))
   q=inverse(x[9:],self.stats[self.h,b][3]);fixed,med=self.rules[self.h,b,self.task];q[fixed]=med[fixed]
   u=np.r_[P-now[:3],Rotation.from_matrix(R@rot(now[3:7]).T).as_rotvec(),q]
   if clip:
    bounds=np.repeat([lim['translation_m'],lim['rotation_rad']],3)
    lo,hi=np.array(self.d['actuator_ranges'][name]).T
    u=np.clip(u,np.r_[-bounds,lo],np.r_[bounds,hi])
   out[1-b,:len(u)]=u
  return out
 def plan(self,net,coll,rgb,s):
  import torch
  from PIL import Image
  state,mask=self.inputs(s)
  # rgb maps front, wrist_right and, on bimanual tasks, wrist_left to HWC uint8.
  names=['front','wrist_right']+(['wrist_left'] if self.task.startswith('bimanual') else [])
  assert all(rgb[k].shape==(256,256,3) for k in names)
  sample=dict(images=[Image.fromarray(rgb[k]) for k in names],instruction=self.instruction)
  from posttrain.adapters.dexjocox.native import DIMS
  if len(names)==2:sample['images'].append(Image.new('RGB',(256,256)))
  device=next(net.parameters()).device
  prefix={k:v.to(device) for k,v in coll.encode([sample],'conditioned').items()}
  with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16):
   return net.predict_actions(prefix,torch.tensor(state[None],device=device),torch.tensor(mask[None],device=device),steps=self.steps,hand_counts=[int(h==self.h) for h in DIMS])[0].float().cpu().numpy()
