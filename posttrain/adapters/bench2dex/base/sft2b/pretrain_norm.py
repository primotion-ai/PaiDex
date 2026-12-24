"""Use the pretraining loader's unmodified StepwiseWristNormalizer, with train-split Bench2Dex parameters."""
import json,numpy as np
from posttrain.adapters.bench2dex.base.sft2b.stats import O, CS
from posttrain.data.wrist_stepwise import StepwiseWristNormalizer
def stats58(cfg):
 assert cfg['version']==3
 old=json.load(open(O/'results/normalization.json'))
 for k in ('action','state'):
  for dest,src in [('scale','scale'),('offset','center'),('q01','q01'),('q99','q99'),('valid_counts','valid_counts'),('valid_values_per_dimension','valid_counts')]:
   old[k+'_'+dest]=cfg[k][src][:58]
 w=np.array(cfg['wrist_p99']);old['wrist_stepwise']=dict(xyz_scale=w[:,:,:3].tolist(),rotation_scale=w[:,:,3].tolist(),clip=2.,offset=0,rotation_convention='R0.T @ Rt')
 return old
class StepCodec:
 def __init__(self,robot,path=O/'normalization.json'):
  all_stats=json.loads(path.read_text());assert all_stats['version']==3 and all_stats['group_by'] in ('robot','task')
  if all_stats['group_by']=='task':
   if list(all_stats['robots'])!=[robot] or all_stats['split']!='train' or not all_stats['task']:
    raise ValueError('Expected one robot for one training task')
  cfg=all_stats['robots'][robot];assert cfg['robot']==robot;self.robot=robot;p=stats58(cfg)
  self.active_mask=CS[robot].mask.copy()
  self.fixed=[]
  policy=all_stats.get('joint_policy')
  if policy is not None:
   if policy['robot']!=robot or policy['task']!=all_stats['task_id'] or policy['rule']['version']!='rare_command_v1':
    raise ValueError('Mismatched task joint policy')
   hand=CS[robot]
   axes={int(j):(int(i),int(sign)) for j,i,sign in zip(hand.slot,hand.idx,hand.sign)}
   for fixed in policy['fixed']:
    j=fixed['slot']
    if axes.get(j)!=(fixed['native_index'],fixed['sign']) or not self.active_mask[j] or not np.isfinite(fixed['native_value']):
     raise ValueError('Invalid fixed joint')
    self.active_mask[j]=False
    self.fixed.append(fixed)
   if self.active_mask.tolist()!=policy['active_mask']:raise ValueError('Unexpected active dimensions')
  self.base={k:StepwiseWristNormalizer(p,k) for k in ('action','state')};self.w=np.array(cfg['wrist_p99'],'f')
  self.extra={k:tuple(np.asarray(cfg[k][j][58:62],'f') for j in ('center','scale')) for k in self.base}
 def state(self,s,mask):
  c,v=self.extra['state'];return np.where(mask[:62]&self.active_mask[:62],np.r_[self.base['state'].encode(s[:58]),(s[58:62]-c)/v],0)
 def encode(self,a,s,mask):
  raw=a[:,:58].copy()
  # The pretraining mask marked an entire hand present/absent; our finger mask
  # can contain holes on an otherwise valid hand. Apply joint masking after
  # the reference transform, with a valid placeholder pose on invalid frames.
  for off in (0,29):
   raw[~mask[:,off],off:off+9]=s[off:off+9]
  out=np.zeros((32,67),'f');out[:,:58]=self.base['action'].encode(raw,anchor=s[:58])
  c,v=self.extra['action'];out[:,58:62]=(a[:,58:62]-c)/v
  return np.where(mask&self.active_mask,out,0)
 def decode(self,out,s):
  n=len(out);x=np.zeros((32,58),'f');x[:n]=out[:,:58];a=np.zeros((n,67),'f')
  a[:,:58]=self.base['action'].decode_absolute(x,s[:58])[:n]
  c,v=self.extra['action'];a[:,58:62]=out[:,58:62]*v+c
  for fixed in self.fixed:a[:,fixed['slot']]=fixed['sign']*fixed['native_value']
  return a
