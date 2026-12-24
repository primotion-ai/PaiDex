from pathlib import Path
import json,numpy as np,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from posttrain.adapters.handson.handson_ae.encoding import encode
from posttrain.adapters.handson.handson_ae.optical import transform58
from posttrain.data.joint58_frame import absolute_to_delta
d=Path(__file__).resolve().parent;m=d/'manifest';root=Path(__import__('os').environ.get('HANDSON_DATA','datasets/handson'));rows=[json.loads(l) for l in (m/'train.jsonl').open()];assert all(r['split']=='train' for r in rows)
poses=np.load(m/'world_T_head_optical.npy');sizes=np.array([r['frames'] for r in rows]);ends=sizes.cumsum();n=int(ends[-1])
# Deterministic uniform sample of train windows, matching the pretrain wrist calibration estimator.
ids=np.sort(np.random.default_rng(42).choice(n, min(240000,n),replace=False)); starts=np.r_[0,ends[:-1]];w=np.full((len(ids),32,2,4),np.nan,np.float32); st=np.empty((n,58),np.float32);ac=np.empty_like(st); sides=np.zeros((n,2),bool)
def read(i):
 r=rows[i];p=root/r['data_path'];a,b=starts[i],ends[i];t=pq.read_table(p,columns=['observation.state','action'],use_threads=False);T=np.linalg.inv(poses[r['episode_index']]);S,A=[transform58(encode(t[k].combine_chunks().flatten().to_numpy().reshape(-1,52)),T) for k in ['observation.state','action']];st[a:b]=S;ac[a:b]=A;mask=np.array([k in r['active_sides'] for k in ('left','right')]);sides[a:b]=mask
 l,h=np.searchsorted(ids,[a,b]);v=ids[l:h]-a;ix=v[:,None]+np.arange(32);valid=ix<len(A);delta=absolute_to_delta(A[ix.clip(max=len(A)-1)],S[v]).reshape(len(v),32,2,29);val=np.concatenate((np.abs(delta[...,:3]),np.abs(delta[...,3:9]).max(-1,keepdims=True)),-1);w[l:h]=np.where((valid[:,:,None]&mask)[...,None],val,np.nan)
with ThreadPoolExecutor(12) as ex:
 for i,_ in enumerate(ex.map(read,range(len(rows)))):
  if i%2000==0:print('read',i,len(rows),flush=True)
q=np.maximum(np.nanquantile(w,.99,axis=0),.001);counts=np.isfinite(w[...,0]).sum(0)
out=dict(representation='bimanual_wuji_joint58_absolute_B_v1',action_delta_mode='absolute',state_representation='wuji_B_absolute58_v1',source_action_version='absolute_wrist_eef6d_wuji_state_anglefirst_B_v1',rotation_delta_convention='six_columns_absolute_camera_rotation',action_clipping=False,fit_split='train',fit_frames=n,episodes=len(rows),wrist_stepwise=dict(xyz_scale=q[...,:3].tolist(),rotation_scale=q[...,3].tolist(),valid_counts=counts.tolist(),rotation_convention='R0.T @ Rt',clip=2.,sample_windows=len(ids),seed=42,masked_inactive=True,minimum_scale=.001))
for k,ar in [('state',st),('action',ac)]:
 qs=np.concatenate([np.quantile(ar[:,h*29:h*29+29] if k=='state' else ar[sides[:,h],h*29:h*29+29],[.01,.99],axis=0) for h in range(2)],axis=1);lo,hi=qs
 out.update({k+'_offset':((lo+hi)/2).tolist(),k+'_scale':np.maximum((hi-lo)/2,1e-6).tolist(),k+'_q01':lo.tolist(),k+'_q99':hi.tolist()})
assert np.isfinite(q).all() and counts.min()>0
(m/'normalization.tmp').write_text(json.dumps(out,indent=1));(m/'normalization.tmp').replace(m/'normalization.json');print('complete',n,counts.min(),flush=True)
