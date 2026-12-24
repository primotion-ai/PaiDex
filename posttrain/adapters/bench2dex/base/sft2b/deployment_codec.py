"""Deployment boundary. Always supply the exact Bench2Dex robot key and observed native qpos."""
import copy
import numpy as np
from posttrain.adapters.bench2dex.base.sft2b.stats import CS,O
from posttrain.adapters.bench2dex.base.sft2b.pretrain_norm import StepCodec
class NativeCodec:
 def __init__(self,robot,norm_path=O/'normalization.json'):
  self.hand=copy.copy(CS[robot]);self.codec=StepCodec(robot,norm_path)
  self.hand.mask=self.codec.active_mask.copy()
 def anchor(self,qpos):
  q=np.asarray(qpos,dtype='f');h=self.hand
  if q.shape!=(h.n,) or not np.isfinite(q).all():raise ValueError('invalid native qpos')
  s=np.zeros(62,'f');s[h.slot]=q[h.idx]*h.sign
  for i,arm in enumerate(h.arms):s[i*29:i*29+9]=arm.encode(q[None],limit=False)[0]
  return s
 def state(self,qpos):
  return self.codec.state(self.anchor(qpos),self.hand.mask)
 def actions(self,out,qpos):
  raw=self.codec.decode(np.asarray(out,'f'),self.anchor(qpos))
  c,v=self.hand.affine['action'];native=self.hand.decode((raw-c)/v,qpos)
  for x in self.codec.fixed:native[:,x['native_index']]=x['native_value']
  return native
