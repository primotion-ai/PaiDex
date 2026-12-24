"""32 independent RGB observations per lossless video, labels/text in one Parquet.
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

VERSION='paidex_video32_joint67_absolute_lossless_v1'
STORAGE='video32_joint67_ffv1_v1'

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

def write_pack(root,pack_id,samples,origins,split='train'):
 """Write/fully validate both files before publishing. Caller owns the pack ID."""
 assert 0<len(samples)<=32 and len(samples)==len(origins)
 root=Path(root);base=Path('packs')/f'{pack_id//4096:06x}'/f'{pack_id:012d}'
 video=root/base.with_suffix('.mkv');labels=root/base.with_suffix('.parquet');video.parent.mkdir(parents=True,exist_ok=True)
 if video.exists() or labels.exists():raise FileExistsError(str(video))
 tv=video.with_suffix(f'.tmp.{os.getpid()}.mkv');tl=labels.with_suffix(f'.tmp.{os.getpid()}.parquet')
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
  with av.open(str(tv),'w',format='matroska') as out:
   stream=out.add_stream('ffv1',rate=30);stream.width=448;stream.height=448;stream.pix_fmt='bgr0';stream.codec_context.gop_size=1;stream.codec_context.thread_count=1
   stream.options={'level':'3','coder':'1','context':'1','slicecrc':'1'}
   for i,img in enumerate(images):
    f=av.VideoFrame.from_ndarray(img,format='rgb24');f.pts=i;f.time_base=Fraction(1,30)
    for packet in stream.encode(f):out.mux(packet)
   for packet in stream.encode():out.mux(packet)
  pts=[]
  with av.open(str(tv),'r') as inp:
   st=inp.streams.video[0];time_base=st.time_base
   for i,frame in enumerate(inp.decode(st)):
    if i>=len(images) or not frame.key_frame:raise ValueError('Unexpected frame count or inter-coded frame')
    if not np.array_equal(frame.to_ndarray(format='rgb24'),images[i]):raise ValueError('Video RGB pixel mismatch')
    pts.append(frame.pts)
  assert len(pts)==len(samples) and len(set(pts))==len(samples)
  vh=digest(tv);rows=[]
  for i,(meta,a,origin) in enumerate(zip(metas,arrays,origins)):
   row={'frame_id':i,'video_pts':pts[i],'sample_id':origin['sample_id'],'source_gt_path':origin['gt_path'],'source_archive_row':origin['archive_row'],'data_source':origin.get('data_source'),'split':split,'instruction':meta['instruction'],'subtask':meta.get('subtask'),'task_name':meta.get('task_name'),'task_details':meta.get('task_details'),'source_package':meta['package'],'observation_row':int(meta['observation_row']),'timestamp':float(meta['timestamp']),'rgb_sha256':rgb_digest(images[i]),'metadata_json':json.dumps(meta,ensure_ascii=False,separators=(',',':'),default=json_default)}
   row.update({'array__'+k:v.tobytes() for k,v in a.items()});rows.append(row)
  table=pa.Table.from_pylist(rows);metadata={b'video32.version':VERSION.encode(),b'video32.arrays':json.dumps(specs,sort_keys=True).encode(),b'video32.video_sha256':vh.encode(),b'video32.time_base':json.dumps([time_base.numerator,time_base.denominator]).encode(),b'video32.kind':b'independent_observation_images'}
  table=table.replace_schema_metadata(metadata);pq.write_table(table,tl,compression='zstd',row_group_size=32)
  check=pq.read_table(tl);assert check.num_rows==len(rows)
  for i,row in enumerate(check.to_pylist()):
   assert row['metadata_json']==rows[i]['metadata_json']
   for k,v in arrays[i].items():assert row['array__'+k]==v.tobytes()
  # Per-pack receipt lives in the shared journal, not an extra inode per pack.
  for p in (tv,tl):
   with p.open('rb') as f:os.fsync(f.fileno())
  tv.replace(video);tl.replace(labels)
  return {'version':VERSION,'pack_id':pack_id,'video':str(base.with_suffix('.mkv')),'labels':str(base.with_suffix('.parquet')),'length':len(samples),'split':split,'video_sha256':vh,'labels_sha256':digest(labels),'video_bytes':video.stat().st_size,'labels_bytes':labels.stat().st_size,'sample_ids':[x['sample_id'] for x in origins],'all_pixels_verified':True,'all_labels_verified':True}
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
  self._pid=os.getpid();self.cache=OrderedDict();self.max_cache=int(config.get('video32_cache_packs',2))
  self.pack_ids=[];lengths=[];seen=set()
  with Path(manifest).open() as f:
   for line in f:
    e=json.loads(line)
    if e.get('version')!=VERSION or type(e['pack_id']) is not int or e['pack_id']<0 or not 0<e['length']<=32 or e['pack_id'] in seen:raise ValueError('Invalid/repeated video32 manifest entry')
    pid=e['pack_id'];base=Path('packs')/f'{pid//4096:06x}'/f'{pid:012d}'
    if e['video']!=str(base.with_suffix('.mkv')) or e['labels']!=str(base.with_suffix('.parquet')):raise ValueError('Noncanonical pack paths')
    seen.add(pid);self.pack_ids.append(pid);lengths.append(e['length'])
  self.pack_ids=np.asarray(self.pack_ids,dtype=np.int64);self.ends=np.cumsum(lengths,dtype=np.int64)
  if not len(self.ends):raise ValueError('Empty video32 manifest')
 def __len__(self):return int(self.ends[-1])
 def _pack(self,pid):
  if self._pid!=os.getpid():self.close();self._pid=os.getpid()
  if pid not in self.cache:
   base=Path('packs')/f'{pid//4096:06x}'/f'{pid:012d}';table=pq.read_table(self.root/base.with_suffix('.parquet'));m=table.schema.metadata
   if m[b'video32.version'].decode()!=VERSION:raise ValueError('Wrong video32 schema')
   rows=table.to_pylist()
   if [r['frame_id'] for r in rows]!=list(range(len(rows))):raise ValueError('Frame/label order mismatch')
   container=av.open(str(self.root/base.with_suffix('.mkv')),'r');stream=container.streams.video[0];stream.codec_context.thread_count=1
   if stream.codec_context.name!='ffv1' or stream.width!=448 or stream.height!=448:container.close();raise ValueError('Wrong video codec/dimensions')
   self.cache[pid]={'rows':rows,'specs':json.loads(m[b'video32.arrays']),'container':container,'stream':stream}
   while len(self.cache)>self.max_cache:self.cache.popitem(last=False)[1]['container'].close()
  self.cache.move_to_end(pid);return self.cache[pid]
 def read_raw(self,index,load_image=True):
  if not 0<=index<len(self):raise IndexError(index)
  i=bisect.bisect_right(self.ends,index);pid=int(self.pack_ids[i]);slot=index-(int(self.ends[i-1]) if i else 0);p=self._pack(pid);r=p['rows'][slot];out=json.loads(r['metadata_json'])
  for k,spec in p['specs'].items():out[k]=np.frombuffer(r['array__'+k],dtype=spec['dtype']).reshape(spec['shape']).copy()
  out['images']=[]
  if load_image:
   c,stream=p['container'],p['stream'];c.seek(r['video_pts'],stream=stream,backward=True,any_frame=False);found=None
   for frame in c.decode(stream):
    if frame.pts==r['video_pts']:found=frame.to_ndarray(format='rgb24');break
    if frame.pts>r['video_pts']:break
   if found is None:raise ValueError('Missing exact video frame')
   if self.config.get('video32_verify_rgb',False) and rgb_digest(found)!=r['rgb_sha256']:raise ValueError('RGB checksum mismatch')
   out['images']=[Image.fromarray(found,'RGB')]
  return out
 def __getitem__(self,index):
  s=self.read_raw(index);s.pop('_reference_keypoints',None)
  s['state']=torch.from_numpy(self.state_normalizer.encode(s['state']))
  hand=torch.from_numpy(self.normalizer.encode(s['action']));head=torch.from_numpy(s.pop('head_motion'));s.pop('head_time')
  s['action']=torch.cat((hand,head),dim=-1);s['action_mask']=torch.cat((torch.from_numpy(s['action_mask']),torch.ones_like(head,dtype=torch.bool)),dim=-1);s['head_prediction']=True
  return s
 def window_identity(self,index):
  if not 0<=index<len(self):raise IndexError(index)
  i=bisect.bisect_right(self.ends,index);pid=int(self.pack_ids[i]);slot=index-(int(self.ends[i-1]) if i else 0);r=self._pack(pid)['rows'][slot]
  return {'shard':str(Path(r['source_gt_path']).with_name('samples.parquet')),'gt_path':r['source_gt_path']},int(r['source_archive_row'])
 def reference_keypoints(self,index):return self.read_raw(index,load_image=False)['_reference_keypoints']
 def close(self):
  for p in self.cache.values():p['container'].close()
  self.cache.clear()
 def __getstate__(self):
  d=self.__dict__.copy();d['cache']=OrderedDict();d['_pid']=None;return d
 def __del__(self):
  if hasattr(self,'cache'):self.close()
