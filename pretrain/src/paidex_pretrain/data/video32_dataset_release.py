"""32 independent RGB observations per H.265 CRF18 intra-only video, labels/text in one Parquet.
The video is a storage group, never a temporal training sequence.
"""
import bisect,hashlib,json,os,time
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from .joint58_frame import Joint58Normalizer,ABSOLUTE_REPRESENTATION
from .joint58_dataset import Joint58Dataset
from .quality_rejections import quality_bad,rejection

VERSION='paidex_video32_joint67_absolute_h265_crf18_intra_v1'
STORAGE='video32_joint67_h265_crf18_intra_v1'
INLINE_VERIFICATION='packet_index_only_v1'

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def rgb_digest(a):return hashlib.sha256(np.asarray(a,dtype=np.uint8).tobytes()).hexdigest()
def json_default(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def safe_path(root,relative):
 p=Path(relative)
 if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe pack path')
 return root/p

def packet_index(video,expected_length):
 """Read container packet PTS/keyframe flags without decoding image pixels."""
 with av.open(str(video),'r') as inp:
  stream=inp.streams.video[0];time_base=stream.time_base
  if stream.codec_context.name!='hevc' or (stream.width,stream.height)!=(448,448):raise ValueError('Unexpected encoded stream')
  packets=[packet for packet in inp.demux(stream) if packet.size]
  pts=[packet.pts for packet in packets]
  assert len(pts)==expected_length and all(p is not None for p in pts)
  assert len(set(pts))==expected_length and pts==sorted(pts)
  assert all(packet.is_keyframe for packet in packets)
 return pts,time_base

def write_pack(root,pack_id,samples,origins,split='train',_rejected=None,_input_ids=None):
 """Write paired files; check packet indexing and file integrity without pixel/readback checks."""
 assert 0<len(samples)<=32 and len(samples)==len(origins)
 rejected=list(_rejected or []);input_ids=_input_ids or [o['sample_id'] for o in origins]
 root=Path(root);base=Path('packs')/f'{pack_id//4096:06x}'/f'{pack_id:012d}'
 video=root/base.with_suffix('.mp4');labels=root/base.with_suffix('.parquet');video.parent.mkdir(parents=True,exist_ok=True)
 if video.exists() or labels.exists():raise FileExistsError(str(video))
 tv=video.with_suffix(f'.tmp.{os.getpid()}.mp4');tl=labels.with_suffix(f'.tmp.{os.getpid()}.parquet')
 arrays=[];metas=[];images=[];specs=None
 try:
  for sample in samples:
   assert len(sample['images'])==1 and sample['images'][0].size==(448,448)
   image=np.asarray(sample['images'][0].convert('RGB'));images.append(image)
   a={k:np.ascontiguousarray(v) for k,v in sample.items() if isinstance(v,np.ndarray)}
   spec={k:{'dtype':v.dtype.str,'shape':list(v.shape)} for k,v in a.items()}
   if specs is None:specs=spec
   if spec!=specs:raise ValueError('Inconsistent array schema within video pack')
   arrays.append(a);metas.append({k:v for k,v in sample.items() if k!='images' and k not in a})
  with av.open(str(tv),'w',format='mp4',options={'movflags':'+faststart'}) as out:
   stream=out.add_stream('libx265',rate=30);stream.width=448;stream.height=448;stream.pix_fmt='yuv420p';stream.codec_context.gop_size=1;stream.codec_context.thread_count=1;stream.codec_context.codec_tag='hvc1'
   stream.options={'preset':'fast','x265-params':'crf=18:keyint=1:min-keyint=1:scenecut=0:bframes=0:open-gop=0:pools=none:frame-threads=1:wpp=0:log-level=error'}
   for i,img in enumerate(images):
    f=av.VideoFrame.from_ndarray(img,format='rgb24');f.pts=i;f.time_base=Fraction(1,30)
    for packet in stream.encode(f):out.mux(packet)
   for packet in stream.encode():out.mux(packet)
  pts,time_base=packet_index(tv,len(samples))
  vh=digest(tv);rows=[]
  for i,(meta,a,origin) in enumerate(zip(metas,arrays,origins)):
   row={'frame_id':i,'video_pts':pts[i],'sample_id':origin['sample_id'],'source_gt_path':origin['gt_path'],'source_archive_row':origin['archive_row'],'data_source':origin.get('data_source'),'split':split,'instruction':meta['instruction'],'subtask':meta.get('subtask'),'task_name':meta.get('task_name'),'task_details':meta.get('task_details'),'source_package':meta['package'],'observation_row':int(meta['observation_row']),'timestamp':float(meta['timestamp']),'rgb_sha256':None,'source_rgb_sha256':rgb_digest(images[i]),'rgb_mae':None,'rgb_psnr_db':None,'data_generation':'new' if meta.get('data_generation')=='new' else 'old','metadata_json':json.dumps(meta,ensure_ascii=False,separators=(',',':'),default=json_default)}
   row.update({'array__'+k:v.tobytes() for k,v in a.items()});rows.append(row)
  table=pa.Table.from_pylist(rows);metadata={b'video32.version':VERSION.encode(),b'video32.arrays':json.dumps(specs,sort_keys=True).encode(),b'video32.video_sha256':vh.encode(),b'video32.time_base':json.dumps([time_base.numerator,time_base.denominator]).encode(),b'video32.kind':b'independent_observation_images',b'video32.codec':b'hevc_crf18_yuv420p_all_intra',b'video32.pixel_lossless':b'false'}
  metadata[b'video32.input_sample_ids']=json.dumps(input_ids).encode()
  metadata[b'video32.rejected_samples']=json.dumps(rejected,allow_nan=False).encode()
  metadata[b'video32.inline_verification']=INLINE_VERIFICATION.encode()
  table=table.replace_schema_metadata(metadata);pq.write_table(table,tl,compression='zstd',row_group_size=32)
  # Per-pack receipt lives in the shared journal, not an extra inode per pack.
  for p in (tv,tl):
   with p.open('rb') as f:os.fsync(f.fileno())
  tv.replace(video);tl.replace(labels)
  return {'version':VERSION,'pack_id':pack_id,'video':str(base.with_suffix('.mp4')),'labels':str(base.with_suffix('.parquet')),'length':len(samples),'split':split,'video_sha256':vh,'labels_sha256':digest(labels),'video_bytes':video.stat().st_size,'labels_bytes':labels.stat().st_size,'sample_ids':[x['sample_id'] for x in origins],'all_decoded_frames_verified':False,'pixel_lossless':False,'all_labels_verified':False,'packet_index_verified':True,'inline_verification':INLINE_VERIFICATION,'input_sample_ids':input_ids,'rejected_samples':rejected}
 except BaseException:
  for p in (tv,tl):
   if p.exists():p.unlink()
  raise

class Video32Dataset(Joint58Dataset):
 action_dim=67
 action_coordinate_indices=None
 representation=ABSOLUTE_REPRESENTATION
 action_delta_mode='absolute'
 is_delta=False
 is_camera=False
 include_head=False
 head_prediction=True
 def __init__(self,manifest,normalization,config):
  self.manifest=str(Path(manifest).resolve());self.config=dict(config)
  if config.get('storage_format')!=STORAGE or config.get('image_size')!=448 or config.get('horizon')!=32 or config.get('action_delta_mode')!='absolute' or not config.get('head_motion_target'):raise ValueError('Video32 requires the frozen absolute joint67/448/horizon32 config')
  h=config.get('head_motion_conditioning',{});self.head_config=dict(h);self.head_enabled=True
  if not h.get('enabled') or h.get('translation_scale')!=.03 or h.get('rotation_scale')!=.1:raise ValueError('Head scale mismatch')
  from .head_motion import resolve_path
  self.root=resolve_path(config['data_root']);self.normalizer=Joint58Normalizer(json.loads(Path(normalization).read_text()));self.state_normalizer=Joint58Normalizer(self.normalizer.stats,'state')
  if getattr(self.normalizer,'action_delta_mode',None)=='observation_wrist_only':
   self.action_delta_mode='observation_wrist_only'
   self.representation=self.normalizer.stats['effective_action_representation']
  self.subtask_overlay=None
  if config.get('video32_subtask_overlay') and Path(manifest).name=='train.jsonl':
   from .release_overlay import EgoscaleSubtaskOverlay
   overlay=Path(config['video32_subtask_overlay'])
   self.subtask_overlay=EgoscaleSubtaskOverlay(resolve_path(overlay if overlay.is_absolute() else self.root/overlay))
  self.human_subtask_overlay=None
  if config.get('video32_human_subtask_overlay') and Path(manifest).name=='train.jsonl':
   from .release_overlay import Human100KSubtaskOverlay
   overlay=Path(config['video32_human_subtask_overlay'])
   self.human_subtask_overlay=Human100KSubtaskOverlay(resolve_path(overlay if overlay.is_absolute() else self.root/overlay))
  self.published_human_overlay=None
  if config.get('video32_human_published_overlay') and Path(manifest).name=='train.jsonl':
   from .release_overlay import PublishedHumanSubtaskOverlay
   overlay=Path(config['video32_human_published_overlay'])
   self.published_human_overlay=PublishedHumanSubtaskOverlay(resolve_path(overlay if overlay.is_absolute() else self.root/overlay))
  self.egostandard_subtask_overlay=None
  if config.get('video32_egostandard_subtask_overlay') and Path(manifest).name=='train.jsonl':
   from .release_overlay import EgoStandardSubtaskOverlay
   overlay=Path(config['video32_egostandard_subtask_overlay'])
   self.egostandard_subtask_overlay=EgoStandardSubtaskOverlay(resolve_path(overlay if overlay.is_absolute() else self.root/overlay))
  self.aligned_stream_overlay=None
  if config.get('video32_aligned_stream_overlay') and Path(manifest).name=='train.jsonl':
   from .release_overlay import AlignedStreamSubtaskOverlay
   overlay=Path(config['video32_aligned_stream_overlay'])
   self.aligned_stream_overlay=AlignedStreamSubtaskOverlay(resolve_path(overlay if overlay.is_absolute() else self.root/overlay))
  self.row_masks={}
  from .head_normalization import HeadNormalizer
  self.head_normalizer=HeadNormalizer(self.normalizer.stats['head_motion']) if config.get('head_quantile_normalization',False) else None
  self._pid=os.getpid();self.cache=OrderedDict();self.max_cache=int(config.get('video32_cache_packs',2))
  self.bundle_specs=[]
  for b in config.get('video32_bundles',[]):
   if (set(b)!=set(['name','pack_id_offset']) or not isinstance(b['name'],str)
       or not b['name'].replace('_','').isalnum() or type(b['pack_id_offset']) is not int
       or b['pack_id_offset']<0 or b['pack_id_offset']%(1<<40)):
    raise ValueError('Invalid video32 bundle mapping')
   self.bundle_specs.append((b['pack_id_offset'],b['name']))
  if self.bundle_specs:
   if self.bundle_specs!=sorted(set(self.bundle_specs)) or self.bundle_specs[0][0]!=0 or len({name for _,name in self.bundle_specs})!=len(self.bundle_specs):raise ValueError('Nonunique or unsorted bundle mapping')
   if len({offset for offset,_ in self.bundle_specs})!=len(self.bundle_specs):raise ValueError('Repeated bundle offset')
  self.source_pack_id_offsets=dict(config.get('video32_source_pack_id_offsets',{}))
  known_names={name for _,name in self.bundle_specs}
  if any(name not in known_names or type(value) is not int or value<0 or value%(1<<40) for name,value in self.source_pack_id_offsets.items()):
   raise ValueError('Invalid source pack ID offset')
  self.packed_order=False
  if Path(manifest).name=='train.jsonl' and (Path(manifest).parent/'packs.npy').is_file():
   from .sampled_manifest import verify_saved_manifest
   verify_saved_manifest(Path(manifest).parent)
   desc=json.loads(Path(manifest).read_text())
   if desc.get('format')!='video32_sampled_48x32_v1':raise ValueError('Wrong sampled index')
   self._sample_path=str(Path(manifest).parent/'packs.npy')
   self._open_sample_index()
   if len(self.pack_ids)!=desc['packs'] or len(self)!=desc['samples']:raise ValueError('Bad sample index length')
   self.packed_order=True
   return
  if config.get('video32_manifest_index_cache') and str(Path(manifest).resolve())==config.get('video32_manifest_index_source'):
   from .manifest_index_cache import attach,cache_path
   attach(self,cache_path(manifest,config))
   return
  self.pack_ids=[];lengths=[];seen=set()
  with Path(manifest).open() as f:
   for line in f:
    e=json.loads(line)
    if e.get('version')!=VERSION or type(e['pack_id']) is not int or e['pack_id']<0 or not 0<e['length']<=32 or e['pack_id'] in seen:raise ValueError('Invalid/repeated video32 manifest entry')
    pid=e['pack_id'];base=self._pack_base(pid)
    if e['video']!=str(base.with_suffix('.mp4')) or e['labels']!=str(base.with_suffix('.parquet')):raise ValueError('Noncanonical pack paths')
    if 'row_mask' in e:
     mask=e['row_mask']
     if (self.aligned_stream_overlay is None or type(mask) is not int
         or not 0<mask<1<<32 or mask.bit_count()!=e['length']):
      raise ValueError('Invalid video32 row mask or missing aligned stream overlay')
     self.row_masks[pid]=mask
    seen.add(pid);self.pack_ids.append(pid);lengths.append(e['length'])
  self.pack_ids=np.asarray(self.pack_ids,dtype=np.int64);self.ends=np.cumsum(lengths,dtype=np.int64)
  if not len(self.ends):raise ValueError('Empty video32 manifest')
 def _open_sample_index(self):
  ix=np.load(self._sample_path,mmap_mode='r',allow_pickle=False)
  if ix.dtype!=np.dtype([('pid','<u8'),('overlay','<u4'),('keep','<u4'),('end','<u4')]) or ix.ndim!=1:raise ValueError('Invalid sampled index schema')
  self._sample_ix=ix;self.pack_ids=ix['pid'];self.ends=ix['end']
 def _pack_base(self,pid):
  # Old single-root objects remain compatible when deserialized by new workers.
  specs=getattr(self,'bundle_specs',[])
  if specs:
   i=bisect.bisect_right([x[0] for x in specs],pid)-1
   if i<0:raise ValueError('Pack ID outside bundle ranges')
   offset,name=specs[i];local=pid-offset
   if not 0<=local<(1<<40):raise ValueError('Pack ID outside bundle range')
   source_pid=local+getattr(self,'source_pack_id_offsets',{}).get(name,0)
   return Path('bundles')/name/'packs'/f'{source_pid//4096:06x}'/f'{source_pid:012d}'
  return Path('packs')/f'{pid//4096:06x}'/f'{pid:012d}'
 def __len__(self):return int(self.ends[-1])
 def _pack(self,pid,original_mask=None):
  if self._pid!=os.getpid():self.close();self._pid=os.getpid()
  if pid not in self.cache:
   base=self._pack_base(pid);table=pq.read_table(self.root/base.with_suffix('.parquet'));m=table.schema.metadata
   if m[b'video32.version'].decode()!=VERSION:raise ValueError('Wrong video32 schema')
   rows=table.to_pylist()
   if [r['frame_id'] for r in rows]!=list(range(len(rows))):raise ValueError('Frame/label order mismatch')
   mask=original_mask if getattr(self,'packed_order',False) else getattr(self,'row_masks',{}).get(pid)
   stream_labels=None
   if mask is not None:
    if mask>>len(rows):
     raise ValueError('Video32 row mask exceeds pack length')
    stream_labels=self.aligned_stream_overlay.pack_labels(pid,mask)
   container=av.open(str(self.root/base.with_suffix('.mp4')),'r');stream=container.streams.video[0];stream.codec_context.thread_count=1
   if stream.codec_context.name!='hevc' or stream.width!=448 or stream.height!=448:container.close();raise ValueError('Wrong video codec/dimensions')
   self.cache[pid]={'rows':rows,'specs':json.loads(m[b'video32.arrays']),'container':container,'stream':stream,'aligned_labels':stream_labels}
   while len(self.cache)>self.max_cache:self.cache.popitem(last=False)[1]['container'].close()
  self.cache.move_to_end(pid);return self.cache[pid]
 def _locate(self,index):
  return self._position(index)[:2]
 def _position(self,index):
  if not 0<=index<len(self):raise IndexError(index)
  i=bisect.bisect_right(self.ends,index);pid=int(self.pack_ids[i]);slot=index-(int(self.ends[i-1]) if i else 0)
  if getattr(self,'packed_order',False):
   mask=int(self._sample_ix['keep'][i]);original=int(self._sample_ix['overlay'][i]) or None
  else:
   mask=getattr(self,'row_masks',{}).get(pid);original=mask
  if mask is not None:
   for _ in range(slot):mask &= mask-1
   slot=(mask & -mask).bit_length()-1
  return pid,slot,original
 def read_raw(self,index,load_image=True):
  pid,slot,original=self._position(index);p=self._pack(pid,original);r=p['rows'][slot];out=json.loads(r['metadata_json'])
  for k,spec in p['specs'].items():out[k]=np.frombuffer(r['array__'+k],dtype=spec['dtype']).reshape(spec['shape']).copy()
  overlay=getattr(self,'subtask_overlay',None)
  human_overlay=getattr(self,'human_subtask_overlay',None)
  standard_overlay=getattr(self,'egostandard_subtask_overlay',None)
  published_human=getattr(self,'published_human_overlay',None)
  label=None
  if overlay is not None or human_overlay is not None or standard_overlay is not None:
   bundle=self._pack_base(pid).parts[:2]
   if overlay is not None and bundle in (('bundles','previous'),('bundles','remaining')):
    label=overlay.find(r['source_package'],r['timestamp'],out['action_timestamps'][-1])
   if human_overlay is not None and bundle in (('bundles','human100k'),('bundles','human100k_increment')):
    if (out.get('subtask') or '').strip().lower() in ('','idle'):
     label=human_overlay.find(out['episode_id'],r['observation_row'],int(out['action_source_rows'][-1]))
   if standard_overlay is not None and bundle==('bundles','egostandard'):
    original=out['original_parquet_row']
    label=standard_overlay.find(original['source_key'],r['timestamp'],original['action_timestamps'][-1])
  if published_human is not None and p['aligned_labels'] is None:
   bundle=self._pack_base(pid).parts[:2]
   if len(bundle)==2 and bundle[0]=='bundles' and bundle[1].startswith('human_'):
    matched=published_human.find(r['source_package'],out.get('episode_id'),r['observation_row'],int(out['action_source_rows'][-1]),bundle[1])
    if matched is not None:
     out['stored_subtask']=out.get('subtask')
     out['subtask_label_source']='human100k_relabeled_snapshot'
     label=matched
  if p['aligned_labels'] is not None:
   label=p['aligned_labels'][slot]
   out['subtask_label_source']='continuous_qwen_relabeled_snapshot'
  if label is not None:
   out.setdefault('stored_subtask',out.get('subtask'))
   out.setdefault('subtask_label_source','frozen_relabeled_snapshot')
   out['relabeled_task'],out['subtask_fields']=label
   out['subtask']=json.dumps(out['subtask_fields'],ensure_ascii=False,separators=(',',':'))
  out['images']=[]
  if load_image:
   c,stream=p['container'],p['stream'];c.seek(r['video_pts'],stream=stream,backward=True,any_frame=False);found=None
   for frame in c.decode(stream):
    if frame.pts==r['video_pts']:found=frame.to_ndarray(format='rgb24');break
    if frame.pts>r['video_pts']:break
   if found is None:raise ValueError('Missing exact video frame')
   if self.config.get('video32_verify_rgb',False):
    if r['rgb_sha256'] is None:raise ValueError('Decoded RGB checksum unavailable: conversion-time pixel checks were disabled')
    if rgb_digest(found)!=r['rgb_sha256']:raise ValueError('RGB checksum mismatch')
   out['images']=[Image.fromarray(found,'RGB')]
  return out
 def __getitem__(self,index):
  s=self.read_raw(index)
  if self.config.get('joint58_rvq_targets'):
   action=s['action'].astype(np.float32);state=s['state'].astype(np.float32)
   if action.shape!=(32,58) or state.shape!=(58,):raise ValueError('Expected absolute Joint58 labels/state')
   valid=s['action_mask'].reshape(32,2,29).all(-1)
   if not np.isfinite(state).all() or not np.isfinite(action[np.repeat(valid,29,-1)]).all():raise ValueError('Nonfinite Joint58 labels')
   s['rvq_absolute']=torch.from_numpy(np.where(np.repeat(valid,29,-1),action,0))
   s['rvq_anchor']=torch.from_numpy(state)
   s['rvq_hand_mask']=torch.from_numpy(valid)
  s.pop('_reference_keypoints',None)
  raw_state=s['state'].copy()
  s['state']=torch.from_numpy(self.state_normalizer.encode(raw_state))
  if getattr(self.normalizer, 'action_delta_mode', None)=='observation_wrist_only':
   hand=torch.from_numpy(self.normalizer.encode(s['action'],s['action_mask'],anchor=raw_state))
  else:hand=torch.from_numpy(self.normalizer.encode(s['action']))
  head=torch.from_numpy(s.pop('head_motion'));s.pop('head_time')
  if getattr(self,"head_normalizer",None) is not None:head=self.head_normalizer.encode(head)
  s['action']=torch.cat((hand,head),dim=-1);s['action_mask']=torch.cat((torch.from_numpy(s['action_mask']),torch.ones_like(head,dtype=torch.bool)),dim=-1);s['head_prediction']=True
  return s
 def window_identity(self,index):
  pid,slot,original=self._position(index);r=self._pack(pid,original)['rows'][slot]
  return {'shard':str(Path(r['source_gt_path']).with_name('samples.parquet')),'gt_path':r['source_gt_path']},int(r['source_archive_row'])
 def reference_keypoints(self,index):return self.read_raw(index,load_image=False)['_reference_keypoints']
 def close(self):
  for name in ('subtask_overlay','human_subtask_overlay','egostandard_subtask_overlay','published_human_overlay','aligned_stream_overlay'):
   overlay=getattr(self,name,None)
   if overlay is not None:overlay.close()
  for p in self.cache.values():p['container'].close()
  self.cache.clear()
 def __getstate__(self):
  d=self.__dict__.copy();d['cache']=OrderedDict();d['_pid']=None
  if d.get('packed_order'):
   for name in ('_sample_ix','pack_ids','ends'):d.pop(name,None)
  if d.get('_manifest_index_cache'):
   for name in ('pack_ids','ends','row_masks'):d.pop(name,None)
  return d
 def __setstate__(self,state):
  self.__dict__.update(state)
  if state.get('packed_order'):self._open_sample_index()
  if state.get('_manifest_index_cache'):
   from .manifest_index_cache import attach
   attach(self,state['_manifest_index_cache'])
 def __del__(self):
  if hasattr(self,'cache'):self.close()
