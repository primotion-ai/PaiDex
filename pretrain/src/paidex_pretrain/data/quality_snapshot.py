"""Read-only extraction snapshot -> filtered indices and train-only quantiles.

Never writes to the source dataset. Quantile tails are review flags, not filters.
Metric motion and geometry checks exclude affected windows. An optional native-
frame head-stability policy also excludes real motion that exceeds the robot's
allowed head movement; those exclusions do not imply faulty annotations.
"""
import argparse,json,os,sqlite3,time,hashlib,multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .hand_frame import REPRESENTATION,HEAD_STATE_REPRESENTATION
from .prepare import split_for
BONES=np.array([(0,1),(1,2),(2,3),(3,4)]+[(a,b) for s in (5,9,13,17) for a,b in ((0,s),(s,s+1),(s+1,s+2),(s+2,s+3))])
BASE_POLICY={'wrist_speed_m_s':20.,'relative_joint_speed_m_s':10.,'maximum_bone_length_m':.20,'bone_reference_multiplier':4.,'head_speed_m_s':20.,'severe_package_fraction':.90}
POLICY=BASE_POLICY.copy()
_CREATED_DIRS=set()
def is_head_reason(reason):
 name=reason.removeprefix('motion_filter/')
 return name.startswith('head_') or name in ('invalid_head_state','native_head_invalid','extreme_head_world_position','gross_head_discontinuity')
def quality_path(output,key,suffix='npz',write=False):
 sharded=Path(output)/'quality'/key[:2]/f'{key}.{suffix}'
 if write:
  if sharded.parent not in _CREATED_DIRS:
   sharded.parent.mkdir(parents=True,exist_ok=True);_CREATED_DIRS.add(sharded.parent)
  return sharded
 return sharded if sharded.exists() else Path(output)/'quality'/f'{key}.{suffix}'
def init(motion_policy=None):
 pa.set_cpu_count(1);pa.set_io_thread_count(1)
 POLICY.clear();POLICY.update(BASE_POLICY)
 if motion_policy:
  POLICY['strict_window_filter']=json.loads(Path(motion_policy).read_text())
  POLICY['severe_package_fraction']=1.0
def check_package(data_root,output,item,action_probability,state_probability,reuse_quality=None):
 root=Path(data_root);out=Path(output);key=item['key'];p=root/'packages'/key
 if reuse_quality:
  previous=Path(reuse_quality)/'quality'
  report_path=quality_path(reuse_quality,key,'json');cache_path=quality_path(reuse_quality,key)
  if report_path.exists() and cache_path.exists():
   report=json.loads(report_path.read_text())
   assert report['source']==item['source'] and report['split']==item['split'] and report['original_windows']==item['samples']
   for suffix in ('json','npz'):
    destination=quality_path(out,key,suffix,write=True)
    if not destination.exists():destination.symlink_to(quality_path(reuse_quality,key,suffix))
   return report,np.empty((0,126),np.float32),np.empty((0,142),np.float32)
 rows=pq.read_table(p/'samples.parquet').to_pylist()
 with np.load(p/'actions.npz',allow_pickle=False) as z:
  xyz=z['actions'].astype(np.float64).reshape(-1,2,21,3);source=z['source_rows'];times=z['timestamps']
 assert rows and all(r['representation']==REPRESENTATION for r in rows)
 dt=np.diff(times);continuous=(np.diff(source)==1)&(dt>0)
 wrists=xyz[:,:,0];relative=xyz-wrists[:,:,None]
 wrist_speed=np.linalg.norm(np.diff(wrists,axis=0),axis=-1)/np.maximum(dt[:,None],1e-8)
 shape_speed=np.linalg.norm(np.diff(relative,axis=0),axis=-1)/np.maximum(dt[:,None,None],1e-8)
 bad_edge=continuous&((wrist_speed.max(1)>POLICY['wrist_speed_m_s'])|(shape_speed.max((1,2))>POLICY['relative_joint_speed_m_s']))
 lengths=np.linalg.norm(xyz[:,:,BONES[:,0]]-xyz[:,:,BONES[:,1]],axis=-1)
 reference=np.nanmedian(lengths,axis=0)
 bad_frame=(~np.isfinite(xyz).all((1,2,3)))|np.any(lengths>np.maximum(POLICY['maximum_bone_length_m'],POLICY['bone_reference_multiplier']*reference)[None],axis=(1,2))
 head=np.array([r['head_pose'] for r in rows]);obs_times=np.array([r['timestamp'] for r in rows]);head_dt=np.diff(obs_times)
 head_speed=np.linalg.norm(np.diff(head[:,:3],axis=0),axis=1)/np.maximum(head_dt,1e-8)
 # This interval contains a head-pose fault but cannot localize it more tightly
 # than two current observations. Reject intersecting windows conservatively.
 head_bad=np.flatnonzero((head_dt>0)&(head_speed>POLICY['head_speed_m_s']))
 anchor_indices=np.array([r['state_index'] for r in rows]);target_indices=np.array([r['action_indices'] for r in rows])
 assert target_indices.shape==(len(rows),32)
 anchors=xyz[anchor_indices];origins=anchors[:,:,0]
 y=anchors[:,:,9]-origins;yn=np.linalg.norm(y,axis=-1,keepdims=True);y/=np.maximum(yn,1e-12)
 x=anchors[:,:,5]-anchors[:,:,17];x-=np.sum(x*y,axis=-1,keepdims=True)*y;xn=np.linalg.norm(x,axis=-1,keepdims=True);x/=np.maximum(xn,1e-12)
 rot=np.stack([x,y,np.cross(x,y)],axis=-1)
 local_shape=np.einsum('nhji,nhkj->nhki',rot,anchors-origins[:,:,None])
 delta=np.einsum('nhji,nthkj->nthki',rot,xyz[target_indices]-anchors[:,None]).reshape(len(rows),32,126)
 rp=np.einsum('nji,nj->ni',rot[:,0],origins[:,1]-origins[:,0])
 rr=np.einsum('nji,njk->nik',rot[:,0],rot[:,1])
 state=np.concatenate([local_shape.reshape(len(rows),126),rp,rr[:,:,:2].transpose(0,2,1).reshape(len(rows),6),head],axis=1)
 strict_flags=None
 if POLICY.get('strict_window_filter'):
  from .motion_quality import strict_window_flags
  low=np.array([r['valid_context_start_row'] for r in rows]);high=np.array([r['valid_context_end_row'] for r in rows])
  strict_flags,_,_=strict_window_flags(xyz,source,times,head,obs_times,anchor_indices,target_indices,low,high,POLICY['strict_window_filter'])
  if POLICY['strict_window_filter'].get('stationary_head'):
   from .head_quality import load_native_head,stationary_head_flags
   native_head,native_valid=load_native_head(item['source'],source,times,out/'native_head'/key[:2]/f'{key}.npz')
   np.testing.assert_allclose(native_head[anchor_indices],head,atol=1e-6,rtol=1e-6)
   head_flags,head_metrics=stationary_head_flags(native_head,native_valid,times,anchor_indices,target_indices,POLICY['strict_window_filter']['stationary_head'])
   strict_flags.update(head_flags)
 rejected=[];kept=[];reasons=[];bad_edges_source=source[:-1][bad_edge];bad_frames_source=source[bad_frame]
 for i,row in enumerate(rows):
  a=row['observation_row'];lo=row['valid_context_start_row'];hi=row['valid_context_end_row'];why=[]
  if np.any((bad_edges_source>=lo)&(bad_edges_source<hi)):why.append('gross_motion_discontinuity')
  if np.any((bad_frames_source>=lo)&(bad_frames_source<=hi)):why.append('gross_joint_geometry')
  if strict_flags is None and any(row['timestamp']+32/row['source_fps']>=obs_times[h] and row['timestamp']-3/row['source_fps']<=obs_times[h+1] for h in head_bad):why.append('gross_head_discontinuity')
  if strict_flags is not None:
   why.extend('motion_filter/'+name for name,mask in strict_flags.items() if mask[i])
  if np.any(yn[i]<1e-6) or np.any(xn[i]<1e-6):why.append('degenerate_observation_frame')
  assert source[anchor_indices[i]]==a and np.array_equal(source[target_indices[i]],np.arange(a+1,a+33))
  if why:rejected.append(i);reasons.append({'row':i,'observation_row':a,'reasons':why})
  else:kept.append(i)
 severe=len(rejected)/len(rows)>=POLICY['severe_package_fraction']
 if severe:kept=[]
 kept=np.array(kept,dtype=np.int32);rng=np.random.default_rng(int(key[:16],16))
 sampled_action=np.empty((0,126),dtype=np.float32);sampled_state=np.empty((0,142),dtype=np.float32)
 if item['split']=='train' and len(kept):
  values=delta[kept].reshape(-1,126);sampled_action=values[rng.random(len(values))<action_probability].astype(np.float32)
  values=state[kept];sampled_state=values[rng.random(len(values))<state_probability].astype(np.float32)
 cache=quality_path(out,key,write=True)
 cached={'row_indices':kept,'window_min':delta[kept].min(1).astype(np.float32),'window_max':delta[kept].max(1).astype(np.float32)}
 if POLICY.get('strict_window_filter',{}).get('stationary_head'):
  cached.update({f'head_{name}':values[kept].astype(np.float32) for name,values in head_metrics.items()})
 np.savez_compressed(cache,**cached)
 report={'key':key,'source':item['source'],'split':item['split'],'original_windows':len(rows),'kept_windows':len(kept),'severe_package':severe,'bad_edge_count':int(bad_edge.sum()),'bad_frame_count':int(bad_frame.sum()),'bad_head_intervals':len(head_bad),'excluded':reasons,'maximum_wrist_speed_m_s':float(wrist_speed[continuous].max()) if continuous.any() else 0.,'maximum_relative_joint_speed_m_s':float(shape_speed[continuous].max()) if continuous.any() else 0.}
 quality_path(out,key,'json',write=True).write_text(json.dumps(report))
 return report,sampled_action,sampled_state

def main(args):
 init(getattr(args,'motion_policy',None))
 root=Path(args.data_root).resolve();out=Path(args.output).resolve()
 if root==out or root in out.parents:raise ValueError('Output must be separate from extracted dataset')
 out.mkdir(parents=True,exist_ok=True);(out/'quality').mkdir(exist_ok=True)
 fixed_stats=None
 if getattr(args,'normalization_from',None):
  fixed_stats=json.loads(Path(args.normalization_from).read_text())
  assert fixed_stats['representation']==REPRESENTATION and fixed_stats['state_representation']==HEAD_STATE_REPRESENTATION and fixed_stats['fit_split']=='train' and Path(fixed_stats['data_root']).resolve()==root
 if getattr(args,'reuse_quality',None):
  assert fixed_stats is not None,'Reusing quality results requires frozen normalization'
  old=json.loads((Path(args.reuse_quality)/'snapshot.json').read_text())
  assert old['policy']==POLICY and Path(old['data_root']).resolve()==root
 progress=Path(args.progress_db) if getattr(args,'progress_db',None) else root/'progress.sqlite'
 db=sqlite3.connect(f'file:{progress}?mode=ro',uri=True)
 snapshot=[]
 for key,name,result in db.execute("select key,name,result from jobs where status='success' order by key"):
  r=json.loads(result)
  if r.get('preprocessing_revision')!=3:continue
  snapshot.append({'key':key,'source':r['source'],'samples':r['samples'],'split':split_for(name,.05)})
 db.close();assert snapshot
 (out/'snapshot.json').write_text(json.dumps({'data_root':str(root),'packages':snapshot,'policy':POLICY,'quantile_tail_policy':'review_only','action_quantile_target':args.quantile_rows,'state_quantile_target':100000},indent=2))
 ntrain=sum(r['samples'] for r in snapshot if r['split']=='train');pa_prob=min(1,args.quantile_rows/(ntrain*32));ps_prob=min(1,100000/ntrain)
 if fixed_stats is not None:pa_prob=ps_prob=0
 actions=[];states=[];reports=[];started=time.monotonic();last=started
 with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(getattr(args,'motion_policy',None),)) as pool:
  pending={};iterator=iter(snapshot);exhausted=False
  while pending or not exhausted:
   while not exhausted and len(pending)<2*args.workers:
    try:item=next(iterator)
    except StopIteration:exhausted=True;break
    f=pool.submit(check_package,str(root),str(out),item,pa_prob,ps_prob,getattr(args,'reuse_quality',None));pending[f]=item
   if not pending:break
   done,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
   for f in done:
    pending.pop(f);report,a,s=f.result();reports.append(report)
    if len(a):actions.append(a)
    if len(s):states.append(s)
   if time.monotonic()-last>30:
    print(json.dumps({'stage':'quality_filter','done':len(reports),'total':len(snapshot),'elapsed_seconds':time.monotonic()-started}),flush=True);last=time.monotonic()
 if fixed_stats is None:
  a=np.concatenate(actions);s=np.concatenate(states);assert len(a)>100 and len(s)>100
  print(json.dumps({'stage':'quantiles','action_vectors':len(a),'state_vectors':len(s)}),flush=True)
  aq=np.quantile(a,[.01,.99],axis=0);sq=np.quantile(s,[.01,.99],axis=0)
  state_scale=np.maximum(np.maximum(abs(sq[0]),abs(sq[1])),1e-5);state_scale[129:135]=1;state_scale[-4:]=1
  stats={'representation':REPRESENTATION,'fields':['left_hand/world_tracks','right_hand/world_tracks'],'state_representation':HEAD_STATE_REPRESENTATION,'data_root':str(root),'fit_split':'train','scale_method':'q01_q99','action_q01':aq[0].tolist(),'action_q99':aq[1].tolist(),'action_scale':np.maximum((aq[1]-aq[0])/2,1e-6).tolist(),'state_scale':state_scale.tolist(),'state_scale_method':'symmetric_train_q01_q99_position_identity_rotation','action_clipping':True,'state_clipping':False,'action_quantile_vectors':len(a),'state_quantile_vectors':len(s)}
 else:
  stats=fixed_stats;aq=np.array([stats['action_q01'],stats['action_q99']]);a=None
 (out/'normalization.json').write_text(json.dumps(stats,indent=2))
 totals={'snapshot_packages':len(snapshot),'original_windows':sum(r['original_windows'] for r in reports),'kept_windows':sum(r['kept_windows'] for r in reports),'severe_packages':sum(r['severe_package'] for r in reports),'quantile_review_windows':0,'elapsed_seconds':time.monotonic()-started}
 reason_counts=Counter();exclusive_counts=Counter()
 for r in reports:
  for rejected in r['excluded']:
   reason_counts.update(rejected['reasons'])
   head=any(is_head_reason(v) for v in rejected['reasons']);other=any(not is_head_reason(v) for v in rejected['reasons'])
   exclusive_counts['both' if head and other else 'head_only' if head else 'other_only']+=1
 totals['excluded_windows']=totals['original_windows']-totals['kept_windows']
 totals['exclusion_reason_counts']=dict(reason_counts)
 totals['exclusive_exclusion_counts']={name:exclusive_counts[name] for name in ('head_only','other_only','both')}
 totals['kept_head_motion_max']={name:0.0 for name in ('translation','rotation','speed','angular_speed')} if POLICY.get('strict_window_filter',{}).get('stationary_head') else {}
 def read_cache(r):
  with np.load(quality_path(out,r['key'])) as z:
   indices=z['row_indices'];tail=((z['window_min']<aq[0])|(z['window_max']>aq[1])).any(1)
   peaks={name:float(z['head_'+name].max(initial=0)) for name in totals['kept_head_motion_max'] if 'head_'+name in z.files}
   return r,indices.tolist(),indices[tail].tolist(),peaks
 handles={split:(out/(split+'.jsonl.tmp')).open('w') for split in ('train','val')}
 try:
  with (out/'review-q01-q99.jsonl').open('w') as review,ThreadPoolExecutor(max_workers=16) as readers:
   ordered=sorted(reports,key=lambda r:r['key']);indexed=0
   for start in range(0,len(ordered),1024):
    for r,indices,flagged,peaks in readers.map(read_cache,ordered[start:start+1024]):
     if indices:handles[r['split']].write(json.dumps({'shard':f'packages/{r["key"]}/samples.parquet','length':len(indices),'row_indices':indices})+'\n')
     totals['quantile_review_windows']+=len(flagged)
     if flagged:review.write(json.dumps({'key':r['key'],'rows':flagged,'reason':'outside_train_q01_q99','excluded':False})+'\n')
     for name,peak in peaks.items():totals['kept_head_motion_max'][name]=max(totals['kept_head_motion_max'][name],peak)
     indexed+=1
    if time.monotonic()-last>30:
     print(json.dumps({'stage':'indices','done':indexed,'total':len(ordered),'elapsed_seconds':time.monotonic()-started}),flush=True);last=time.monotonic()
 finally:
  for h in handles.values():h.close()
 for split in handles:os.replace(out/(split+'.jsonl.tmp'),out/(split+'.jsonl'))
 totals.update(status='ready',source_dataset_modified=False,normalization_from=getattr(args,'normalization_from',None),elapsed_seconds=time.monotonic()-started,action_normalized_clipping_fraction=float(((a<aq[0])|(a>aq[1])).mean()) if a is not None else None)
 (out/'report.json').write_text(json.dumps(totals,indent=2));print(json.dumps(totals),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--quantile-rows',type=int,default=1000000);p.add_argument('--normalization-from');p.add_argument('--reuse-quality');p.add_argument('--progress-db');p.add_argument('--motion-policy');main(p.parse_args())
