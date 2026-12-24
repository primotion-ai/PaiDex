import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,hashlib,tarfile,collections,resource,shutil
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent)+'/src')
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc,yaml
from paidex_pretrain.data.prepare import action_arrays
from paidex_pretrain.data.extract import select_windows
from paidex_pretrain.data.hand_frame import hand_frames,append_head_pose
from paidex_pretrain.data.motion_quality import strict_window_flags,BONES,span_hits
from paidex_pretrain.data.head_quality import stationary_head_flags
from paidex_pretrain.data.left_camera_frame import rotation_from_pose,REPRESENTATION,GT_REPRESENTATION,STATE_REPRESENTATION,LEFT_CAMERA_KEY
from paidex_pretrain.data.parallel_extract import _pack_video
from identity_head_filter import identity_head_runs,intersecting_runs
from common import C,guard,sha
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def process_package(source_path,output_root,job,numeric_only=False):
 guard()
 repo=Path(str(Path(__file__).resolve().parent));source=Path(source_path);root=Path(output_root)
 assert sha(source/'source_manifest.json')==job['manifest_sha256'],'Source manifest changed since frozen inventory'
 assert sha(source/'meta/info.json')==job['info_sha256'],'Source schema changed since frozen inventory'
 key=job['key'];destination=root/'packages'/key[:2]/key
 assert not destination.exists(),'Refuse to overwrite existing result'
 start=time.perf_counter();cpu=time.process_time();times_stage={};before={}
 def capture(path):
  st=path.stat();before[str(path)]=[st.st_size,st.st_mtime_ns]
 def read_json(path):capture(path);return json.loads(path.read_text())
 def read_table(path,**kwargs):capture(path);return pq.read_table(path,**kwargs)
 config=yaml.safe_load((repo/'configs/data/egoscale.yaml').read_text());policy=json.loads((repo/'configs/data/motion_filter_strict.json').read_text());policy['stationary_head']['maximum_translation_m']=.20;policy['stationary_head']['maximum_rotation_degrees']=20;config['image_resize_mode']='stretch';config['decode_threads']=1;info=read_json(source/'meta/info.json');assert info['fps']==30;eps=read_table(source/'meta/episodes.parquet').to_pylist();assert len(eps)==1;ep=eps[0];annotation_path=source/'meta/custom_annotation.json';annotation=read_json(annotation_path) if annotation_path.exists() else {'episodes':[{'spans':[]}]};assert len(annotation['episodes'])==1
 original_tasks=read_table(source/'meta/tasks.parquet').to_pylist();taskmap={int(r['task_index']):r['task'] for r in original_tasks};instructions_map={k:v.strip() if isinstance(v,str) else '' for k,v in taskmap.items()};data=source/info['data_path'].format(chunk_index=ep['data/chunk_index'],file_index=ep['data/file_index']);table=read_table(data,columns=['episode_index','frame_index','timestamp','task_index',*config['action_fields'],*config['validity_fields'].values(),'head/pose','head/valid']);table=table.filter(pc.equal(table['episode_index'],ep['episode_index']));times=np.asarray(table['timestamp'].to_pylist(),dtype=np.float64);frames=np.asarray(table['frame_index'].to_pylist());taskids=np.asarray(table['task_index'].to_pylist());heads=np.asarray(table['head/pose'].to_pylist(),dtype=np.float64);hv=np.asarray(table['head/valid'].to_pylist(),dtype=bool);actions,masks=action_arrays(table,config['action_fields'],config['validity_fields']);xyz=actions.reshape(-1,2,21,3).astype(np.float64);complete=masks.all(-1);instructions=[instructions_map.get(int(i),'') for i in taskids];assert np.isfinite(times).all() and np.all(np.diff(times)>0)
 video=source/info['video_path'].format(video_key=LEFT_CAMERA_KEY,chunk_index=ep[f'videos/{LEFT_CAMERA_KEY}/chunk_index'],file_index=ep[f'videos/{LEFT_CAMERA_KEY}/file_index']);capture(video);offset=float(ep.get(f'videos/{LEFT_CAMERA_KEY}/from_timestamp',0));times_stage['read_metadata_s']=time.perf_counter()-start
 spans=annotation['episodes'][0].get('spans',[])
 def subtask(t):
  labels=[s['label'].strip() for s in spans if isinstance(s.get('label'),str) and s['start_time']<=t<s['end_time'] and s['label'].strip()];return labels[0] if len(labels)==1 else None
 # Classify every 5fps grid point, including boundaries and basic validity failures.
 grid=np.arange(times[0],times[-1]+1e-8,1/config['image_fps']);pos=np.clip(np.searchsorted(times,grid),0,len(times)-1);prev=np.maximum(pos-1,0);pos=np.unique(np.where(np.abs(times[prev]-grid)<np.abs(times[pos]-grid),prev,pos));basic={a:(a,t,lo,hi) for a,t,lo,hi in select_windows(times,frames,complete,instructions,info['fps'],config)};rejections=[];windows=[]
 def reject(a,reason,extras=None):rejections.append({'source':str(source),'video':str(video),'episode_index':int(ep['episode_index']),'observation_row':int(a),'observation_frame':int(frames[a]),'timestamp':float(times[a]),'primary_reason':reason,'additional_reasons':extras or []})
 for a in pos:
  lo=a-3;hi=a+32
  if a not in basic:
   if lo<0 or hi>=len(times):reason='context_boundary'
   elif not complete[lo:hi+1].all():reason='invalid_hand_annotation'
   elif not ((np.diff(frames[lo:hi+1])==1)&(np.abs(np.diff(times[lo:hi+1])-1/info['fps'])<.25/info['fps'])).all():reason='frame_or_timestamp_discontinuity'
   else:reason='missing_or_inconsistent_instruction'
   reject(a,reason);continue
  try:hand_frames(actions[a])
  except ValueError:reject(a,'degenerate_observation_frame');continue
  if not hv[a]:reject(a,'invalid_observation_head_pose');continue
  try:append_head_pose(np.empty(0),heads[a])
  except ValueError:reject(a,'invalid_observation_head_pose');continue
  windows.append(basic[a])
 filter_start=time.perf_counter();kept=[]
 identity_start=time.perf_counter();identity_runs=identity_head_runs(heads,hv,frames,times,info["fps"]);times_stage["identity_head_run_detection_s"]=time.perf_counter()-identity_start
 identity_candidate_hits=sum(bool(intersecting_runs(w[0],w[1],identity_runs)) for w in windows)
 if windows:
  # Legacy compact extraction stores the union of observation and future rows.
  used=np.unique(np.concatenate([np.r_[a,t] for a,t,_,_ in windows]));compact=xyz[used];ct=times[used];anchors=np.searchsorted(used,[w[0] for w in windows]);targets=np.searchsorted(used,np.asarray([w[1] for w in windows]));low=np.asarray([w[2] for w in windows]);high=np.asarray([w[3] for w in windows]);obs=np.asarray([w[0] for w in windows]);flags,metrics,disp=strict_window_flags(compact,used,ct,heads[obs],times[obs],anchors,targets,low,high,policy);headflags,_=stationary_head_flags(heads[used],hv[used],ct,anchors,targets,policy['stationary_head']);flags.pop('head_motion',None);headflags.pop('head_linear_speed',None);headflags.pop('head_angular_speed',None);flags.update(headflags)
  dt=np.diff(ct);continuous=(np.diff(used)==1)&(dt>0);wrists=compact[:,:,0];rel=compact-wrists[:,:,None];ws=np.linalg.norm(np.diff(wrists,axis=0),axis=-1)/np.maximum(dt[:,None],1e-8);ss=np.linalg.norm(np.diff(rel,axis=0),axis=-1)/np.maximum(dt[:,None,None],1e-8);gross_edge=continuous&((ws.max(1)>20)|(ss.max((1,2))>10));lengths=metrics['bone_lengths'];reference=np.nanmedian(lengths,axis=0);gross_frame=(~np.isfinite(compact).all((1,2,3)))|np.any(lengths>np.maximum(.20,4*reference)[None],axis=(1,2));ordered={'gross_motion_discontinuity':span_hits(used[:-1],gross_edge,low,high,'edge'),'gross_joint_geometry':span_hits(used,gross_frame,low,high,'frame'),**{'motion_filter/'+k:v for k,v in flags.items()}}
  # Last legacy gate is the anchor wrist frame degeneracy.
  anch=compact[anchors];orig=anch[:,:,0];y=anch[:,:,9]-orig;yn=np.linalg.norm(y,axis=-1,keepdims=True);y/=np.maximum(yn,1e-12);x=anch[:,:,5]-anch[:,:,17];x-=np.sum(x*y,axis=-1,keepdims=True)*y;xn=np.linalg.norm(x,axis=-1,keepdims=True);ordered['degenerate_observation_frame']=(yn<1e-6).any((1,2))|(xn<1e-6).any((1,2));quality_kept=[]
  for i,w in enumerate(windows):
   hits=intersecting_runs(w[0],w[1],identity_runs)
   if hits:
    reject(w[0],"suspect_identity_head_pose_run");rejections[-1]["identity_runs_row_spans_half_open"]=[list(x) for x in hits];continue
   reasons=[k for k,v in ordered.items() if bool(v[i])]
   if reasons:reject(w[0],reasons[0],reasons[1:]);continue
   quality_kept.append(w[0])
   if disp[i]<=.005:reject(w[0],'both_hands_idle');continue
   try:rotation_from_pose(heads[w[0]])
   except ValueError:reject(w[0],'invalid_camera_conversion_pose');continue
   kept.append(w)
 else:quality_kept=[]
 # Exclude BOTH previous retained sets. Recompute the entire raw scope, not just old head-range failures.
 previous_rows=set();prior_counts={}
 for tag,base in [('original','datasets/previous'),('sixcm','datasets/increment')]:
  pp=Path(base)/'packages'/key[:2]/key/'samples.parquet'
  rr=set(pq.read_table(pp,columns=['observation_row'])['observation_row'].to_pylist()) if pp.exists() and job['scope']=='baseline' else set()
  assert previous_rows.isdisjoint(rr),'Previously retained sets overlap'
  previous_rows.update(rr);prior_counts[tag]=len(rr)
 new_rows={int(w[0]) for w in kept}
 assert previous_rows<=new_rows,('Previously retained windows no longer pass',len(previous_rows-new_rows))
 for w in kept:
  if w[0] in previous_rows:reject(w[0],'already_retained_previous')
 kept=[w for w in kept if w[0] not in previous_rows]
 coverage=None
 if job.get('coverage_rule'):
  spec=job['coverage_rule'];rule_path=Path(spec['path']);assert sha(rule_path)==spec['sha256'],'Coverage rule changed'
  coverage=json.loads(rule_path.read_text());assert coverage['key']==key and coverage['source']==str(source)
  assert set(coverage['candidate_observation_rows'])=={int(w[0]) for w in kept},'Numerical candidates changed since temporal coverage review'
  assert before==coverage['source_stats'],'Source file stats changed since temporal coverage review'
  allowed=set(coverage['allowed_observation_rows']);assert allowed<=set(coverage['candidate_observation_rows'])
  for w in kept:
   if w[0] not in allowed:reject(w[0],'already_covered_same_source_time_bin')
  kept=[w for w in kept if w[0] in allowed]
 counts=collections.Counter(r['primary_reason'] for r in rejections)
 assert len(pos)==len(kept)+len(rejections)
 numerical={'key':key,'source':str(source),'scope':job['scope'],'status':'numeric','native_frames':len(times),'raw_duration_s':len(times)/info['fps'],'grid_candidates':len(pos),'kept_chunks':len(kept),'previous_retained':prior_counts,'primary_rejection_counts':dict(counts),'observation_rows':[int(w[0]) for w in kept],'source_frame_zero':bool(np.array_equal(frames,np.arange(len(frames)))),'source_stats':before}
 if numeric_only:return numerical
 if not kept:
  numerical['status']='empty';return numerical
 guard()
 times_stage['filter_s']=time.perf_counter()-filter_start;times_stage['candidate_selection_s']=filter_start-start-times_stage['read_metadata_s'];conversion_start=time.perf_counter();states=[];gts=[];poses=[];max_error=0
 for a,t,lo,hi in kept:
  R=rotation_from_pose(heads[a]);state=(xyz[a]-heads[a,:3])@R;gt=(xyz[t]-heads[a,:3])@R;states.append(state);gts.append(gt);poses.append(heads[a]);sf=state.astype(np.float32);gf=gt.astype(np.float32);max_error=max(max_error,float(np.max(np.abs(sf.astype(float)@R.T+heads[a,:3]-xyz[a]))),float(np.max(np.abs(gf.astype(float)@R.T+heads[a,:3]-xyz[t]))))
 dtype=np.float64 if max_error>1e-5 else np.float32;states=np.asarray(states,dtype=dtype).reshape(-1,2,21,3);gts=np.asarray(gts,dtype=dtype).reshape(-1,32,2,21,3);poses=np.asarray(poses,dtype=np.float64).reshape(-1,7);times_stage['coordinate_conversion_s']=time.perf_counter()-conversion_start
 root.mkdir(parents=True,exist_ok=True);audit=C/'rejected_chunks'/key[:2];audit.mkdir(parents=True,exist_ok=True);staging=root/'.staging'/key;staging.mkdir(parents=True,exist_ok=False);records={};decode_start=time.perf_counter()
 if kept:
  with tarfile.open(staging/'images.tar','w',format=tarfile.USTAR_FORMAT) as writer:
   records=_pack_video(video,{a:float(times[a]+offset) for a,_,_,_ in kept},writer,LEFT_CAMERA_KEY,config['image_size'],config['png_compression'],1.5/info['fps'],offset,resize_mode='stretch',decode_backend='cpu',png_encoder=config['png_encoder'],decode_threads=1,png_threads=1,png_strategy=config['png_strategy'],png_filter=config['png_filter'])
  assert len(records)==len(kept)
 times_stage['decode_encode_tar_s']=time.perf_counter()-decode_start;save_start=time.perf_counter();rows=[]
 for i,(a,t,lo,hi) in enumerate(kept):
  member,off,size,actual=records[a];label=subtask(times[a]);rows.append({'source_package':str(source),'source_clip_identity':source.name.split('_task_')[0],'episode_index':int(ep['episode_index']),'task_index':int(taskids[t[0]]),'instruction':taskmap.get(int(taskids[t[0]])),'subtask':label,'subtask_missing_or_ambiguous':label is None,'source_fps':float(info['fps']),'observation_row':int(a),'observation_frame':int(frames[a]),'timestamp':float(times[a]),'action_source_rows':t.tolist(),'action_frame_indices':frames[t].tolist(),'action_timestamps':times[t].tolist(),'image_archive':'images.tar','image_member':member,'image_offset':off,'image_length':size,'image_actual_timestamp':actual,'gt_row':i,'representation':REPRESENTATION,'gt_representation':GT_REPRESENTATION,'state_representation':STATE_REPRESENTATION,'format_revision':'fused_left_camera_v3_head20_square448'})
 guard()
 if kept:
  pq.write_table(pa.Table.from_pylist(rows),staging/'samples.parquet',compression='zstd');np.savez(staging/'gt.npz',state_left_camera=states,gt_left_camera=gts,camera_pose_world=poses,observation_rows=np.asarray([w[0] for w in kept],dtype=np.int64))
 calibration={}
 for f in sorted((source/'calibration').glob('*.json')):calibration[f.name]=read_json(f)
 if (source/'meta/custom_metadata.csv').exists():capture(source/'meta/custom_metadata.csv')
 meta={'source_package':str(source),'original_tasks':original_tasks,'custom_annotation':annotation if annotation_path.exists() else None,'calibration':calibration,'fps':info['fps'],'episode_index':int(ep['episode_index']),'source_stats':before,'format_revision':'fused_left_camera_v3_head20_square448','dtype':np.dtype(dtype).name,'float32_world_roundtrip_max_abs_m':max_error,'units':'meters','frame':'observation_fixed_left_camera','quality_policy':policy,'legacy_reference_config':config,'effective_config':{**config,'output':str(root),'roots':[str(source)],'video_keys':[LEFT_CAMERA_KEY],'min_views':1,'representation':REPRESENTATION},'identity_head_filter':{'minimum_native_frames':33,'tolerance':1e-8,'reject_if':'observation_and_future32_intersects_run'},'source_manifest':read_json(source/'source_manifest.json') if (source/'source_manifest.json').exists() else None,'custom_metadata_csv':(source/'meta/custom_metadata.csv').read_text() if (source/'meta/custom_metadata.csv').exists() else None}
 meta['incremental_policy']={'original_source':job['source'],'original_key':key,'previous_retained':prior_counts,'head_translation_m':.20,'head_rotation_degrees':20.,'disabled_filters':['head_motion','head_linear_speed','head_angular_speed'],'non_head_filters_unchanged':True};meta['source_coverage_rule']=job.get('coverage_rule');meta['quality_policy']['disabled_filters']=['head_motion','head_linear_speed','head_angular_speed'];meta['image_transform']={'width':448,'height':448,'resize_mode':'stretch','padding':False};meta['quality_policy']['head_speed']=None;meta['quality_policy']['stationary_head']['maximum_linear_speed_m_s']=None;meta['quality_policy']['stationary_head']['maximum_angular_speed_degrees_s']=None
 (staging/'package_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
 for f,st in before.items():now=Path(f).stat();assert [now.st_size,now.st_mtime_ns]==st,'Source changed during processing'
 counts=collections.Counter(r['primary_reason'] for r in rejections);assert len(pos)==len(kept)+len(rejections);assert set(r['observation_row'] for r in rejections).isdisjoint(w[0] for w in kept)
 import gzip
 with gzip.open(audit/(key+'.jsonl.gz'),'wt') as f:
  for r in sorted(rejections,key=lambda r:r['observation_row']):f.write(json.dumps(r)+'\n')
 times_stage['save_metadata_gt_audit_s']=time.perf_counter()-save_start;elapsed=time.perf_counter()-start;status='success' if kept else 'empty';report={'key':key,'source':str(source),'source_video':str(video),'output_directory':str(destination),'status':status,'native_frames':len(times),'raw_duration_s':len(times)/info['fps'],'grid_candidates':len(pos),'base_valid_candidates':len(windows),'quality_kept_before_idle':len(quality_kept),'kept_chunks':len(kept),'rejected_chunks':len(rejections),'primary_rejection_counts':dict(counts),'identity_head_runs_row_spans_half_open':[list(x) for x in identity_runs],'identity_head_suspect_duration_s':sum(b-a for a,b in identity_runs)/info['fps'],'identity_head_rejected_chunks':identity_candidate_hits,'elapsed_wall_s':elapsed,'cpu_s':time.process_time()-cpu,'stages':times_stage,'raw_video_seconds_per_wall_second':len(times)/info['fps']/elapsed,'kept_chunks_per_wall_second':len(kept)/elapsed,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'workers':1,'decode_threads':1,'png_threads':1,'gpu_used':False,'float32_world_roundtrip_max_abs_m':max_error,'gt_dtype':np.dtype(dtype).name,'video_summary_class':'partially_retained' if kept and rejections else ('fully_retained' if kept else ('all_rejected_multiple_reasons' if len(counts)>1 else 'all_rejected')),'files':{f.name:f.stat().st_size for f in staging.iterdir()},'quality_kept_observation_rows':quality_kept,'selected_observation_rows':[w[0] for w in kept],'timing_scope':'per-package after Python/import startup; not a multiworker throughput benchmark'}
 report['original_source']=job['source'];report['previous_retained']=prior_counts;report['scope']=job['scope'];report['incremental_only']=True
 report['format_revision']='fused_left_camera_v3_head20_square448'
 report['rejection_log']=str(audit/(key+'.jsonl.gz'))
 report.pop('quality_kept_observation_rows',None);report.pop('selected_observation_rows',None)
 guard()
 (staging/'result.json').write_text(json.dumps(report,indent=2));destination.parent.mkdir(parents=True,exist_ok=True);staging.rename(destination)
 report['saved_bytes']=sum(f.stat().st_size for f in destination.iterdir())+(audit/(key+'.jsonl.gz')).stat().st_size
 return report
