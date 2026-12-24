"""Read fused left-camera packages while preserving the legacy sidecar loader."""
import bisect,io,json,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from .gt_archive import CameraGTArchive
from .left_camera_frame import (REPRESENTATION,GT_REPRESENTATION,STATE_REPRESENTATION,
    LEFT_CAMERA_KEY,CameraNormalizer,encode_camera_gt,OBSERVATION_DELTA,validate_delta_mode,ABSOLUTE_CAMERA,ABSOLUTE_REPRESENTATION)

from .hand_frame import (REPRESENTATION as WRIST_REPRESENTATION, SymmetricNormalizer, encode_window, append_head_pose, HEAD_STATE_REPRESENTATION)
from .left_camera_frame import rotation_from_pose

FORMAT='fused_left_camera_v2_identity_head'


def task_condition(meta, row):
    """Keep task-level name/details separate from the existing timed subtask."""
    episodes=meta.get('custom_annotation',{}).get('episodes',[])
    tasks=[ep.get('extras',{}).get('source_task',{}) for ep in episodes]
    matches=[task for task in tasks if task.get('task_id')==row.get('task_index')]
    if len(matches)>1:raise ValueError('Ambiguous task metadata for task_index')
    task=matches[0] if matches else tasks[0] if len(tasks)==1 else {}
    clean=lambda value:value.strip() if isinstance(value,str) else ''
    name=clean(task.get('task_name'))
    details=clean(task.get('details')) or clean(row.get('instruction'))
    return name, details, f'Task name: {name}\nDetails: {details}'

class CompactRows:
    """Store contiguous rows or a single holdout without millions of Python ints."""
    def __init__(self, rows):
        a=np.asarray(rows,dtype=np.int64)
        if len(a)==0 or a[0]<0 or np.any(np.diff(a)<=0):raise ValueError('Rows must be nonempty sorted unique nonnegative indices')
        self.length=len(a);self.skip=None;self.values=None
        if np.array_equal(a,np.arange(len(a))):return
        missing=np.flatnonzero(np.diff(np.r_[-1,a])>1)
        if len(missing)==1 and a[-1]==len(a) and np.array_equal(a,np.arange(len(a))+(np.arange(len(a))>=missing[0])):
            self.skip=int(missing[0]);return
        self.values=a.astype(np.int32) if a[-1]<2**31 else a
    def __len__(self):return self.length
    def __getitem__(self,i):
        if i<0:i+=self.length
        if not 0<=i<self.length:raise IndexError(i)
        return int(self.values[i]) if self.values is not None else i+int(self.skip is not None and i>=self.skip)

class FusedLeftCameraDataset(Dataset):
    def __init__(self,manifest,normalization,config):
        stats=json.loads(Path(normalization).read_text());self.root=Path(stats['data_root']).resolve();self.gt_root=self.root;self.config=config;self.is_camera=config['representation'] in (REPRESENTATION,ABSOLUTE_REPRESENTATION);self.is_delta=config.get('action_delta_mode',OBSERVATION_DELTA)!=ABSOLUTE_CAMERA;self.representation=config['representation'];self.include_head=bool(config.get("include_head_pose",False));self.action_dim=126;self.action_coordinate_indices=None
        if config.get('image_resize_mode','stretch')!='stretch':raise ValueError('Fused training currently requires stretch image resizing')
        if config['representation'] not in (REPRESENTATION,ABSOLUTE_REPRESENTATION,WRIST_REPRESENTATION) or config['video_keys']!=[LEFT_CAMERA_KEY] or (self.is_camera and self.include_head) or config.get('action_keypoint_indices') is not None:raise ValueError('Fused data requires left-only full21 camera representation with compatible coordinate/head state')
        if self.include_head != (stats.get('state_representation')==HEAD_STATE_REPRESENTATION):raise ValueError('Head pose config/normalization mismatch')
        self.action_delta_mode=validate_delta_mode(config.get('action_delta_mode',OBSERVATION_DELTA))
        if self.is_camera and (config['representation'] != stats['representation'] or ((self.action_delta_mode == ABSOLUTE_CAMERA) != (self.representation == ABSOLUTE_REPRESENTATION))):
            raise ValueError('Action representation, mode and normalization mismatch')
        if not self.is_camera and self.action_delta_mode!=OBSERVATION_DELTA:raise ValueError('Previous-frame deltas require fixed left-camera data')
        if config.get('task_text_format','task_name_details_v1')!='task_name_details_v1':raise ValueError('Unsupported task text format')
        normalizer_class=CameraNormalizer if self.is_camera else SymmetricNormalizer
        options={'action_delta_mode':self.action_delta_mode} if self.is_camera else {}
        self.normalizer=normalizer_class(stats,**options);self.state_normalizer=normalizer_class(stats,'state',**options);self.shards=[];ends=[];total=0
        with Path(manifest).open() as f:
            for line in f:
                if not line.strip():continue
                e=json.loads(line)
                if e['representation']!=REPRESENTATION or e['length']!=len(e['row_indices']):raise ValueError('Invalid fused manifest entry')
                for k in ['shard','gt_path']:
                    p=Path(e[k])
                    if p.is_absolute() or '..' in p.parts:raise ValueError('Manifest paths must stay under data root')
                if Path(e['gt_path']).parent!=Path(e['shard']).parent:raise ValueError('GT must belong to the same fused package')
                e['row_indices']=CompactRows(e['row_indices']);self.shards.append(e);total+=e['length'];ends.append(total)
        self.ends=np.asarray(ends,dtype=np.int64);self.tables=OrderedDict();self.task_metadata=OrderedDict();self.actions=OrderedDict();self.image_archives=OrderedDict()
    def __len__(self):return int(self.ends[-1]) if len(self.ends) else 0
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        pos=bisect.bisect_right(self.ends,index);e=self.shards[pos];idx=e['row_indices'][index-(int(self.ends[pos-1]) if pos else 0)];folder=(self.root/e['shard']).parent;shard=e['shard']
        if shard not in self.tables:
            receipt=json.loads((folder/'result.json').read_text());meta=json.loads((folder/'package_metadata.json').read_text())
            if receipt['status']!='success' or meta['format_revision']!=FORMAT or meta['units']!='meters' or meta['frame']!='observation_fixed_left_camera' or meta['source_package']!=e['source_package']:raise ValueError('Fused receipt/metadata mismatch')
            for name in ['samples.parquet','gt.npz','images.tar']:
                if (folder/name).stat().st_size!=receipt['files'][name]:raise ValueError('Fused package size mismatch: '+name)
            table=pq.read_table(self.root/shard)
            if len(table)!=receipt['kept_chunks']:raise ValueError('Fused row count mismatch')
            self.tables[shard]=table;self.task_metadata[shard]=meta
            while len(self.tables)>2:
                evicted,_=self.tables.popitem(last=False);self.task_metadata.pop(evicted,None)
        self.tables.move_to_end(shard);row=self.tables[shard].slice(idx,1).to_pylist()[0];path=e['gt_path']
        if path not in self.actions:
            self.actions[path]=CameraGTArchive(self.root/path)
            while len(self.actions)>2:self.actions.popitem(last=False)[1].close()
        self.actions.move_to_end(path);z=self.actions[path]
        if len(z['state_left_camera'])!=len(self.tables[shard]) or len(z['gt_left_camera'])!=len(self.tables[shard]) or z['camera_pose_world'].shape!=(len(self.tables[shard]),7):raise ValueError('Fused GT row count mismatch')
        if row['format_revision']!=FORMAT or row['representation']!=REPRESENTATION or row['gt_representation']!=GT_REPRESENTATION or row['state_representation']!=STATE_REPRESENTATION or row['source_package']!=e['source_package'] or row['gt_row']!=idx or int(z['observation_rows'][idx])!=row['observation_row']:raise ValueError('Fused row/GT identity mismatch')
        if z['state_left_camera'].shape[1:]!=(2,21,3) or z['gt_left_camera'].shape[1:]!=(config_h:=self.config['horizon'],2,21,3):raise ValueError('Fused GT dimensions mismatch')
        targets=np.asarray(row['action_source_rows']);ts=np.asarray(row['action_timestamps'])
        if len(targets)!=config_h or not np.array_equal(targets,np.arange(row['observation_row']+1,row['observation_row']+1+config_h)) or len(ts)!=config_h or not np.isfinite(ts).all() or np.any(np.diff(ts)<=0) or ts[0]<=row['timestamp']:raise ValueError('Invalid future frame/time alignment')
        anchor=z['state_left_camera'][idx];future=z['gt_left_camera'][idx];pose=z['camera_pose_world'][idx]
        if self.is_camera:
            delta,state,metadata=encode_camera_gt(anchor,future,pose,self.action_delta_mode)
        else:
            delta,state,metadata=encode_window(anchor,future)
            R=rotation_from_pose(pose);translation=np.asarray(pose)[:3]
            metadata['anchor_world']=(np.asarray(anchor).reshape(-1,3)@R.T+translation).reshape(126)
            metadata['origins']=metadata['origins']@R.T+translation
            metadata['rotations']=np.einsum('ij,hjk->hik',R,metadata['rotations'])
            metadata['camera_pose_world']=np.asarray(pose).copy()
            if self.include_head:state=append_head_pose(state,pose)
        mask=np.ones_like(delta,dtype=bool)
        if row['image_archive']!='images.tar' or not row['image_member'].startswith(LEFT_CAMERA_KEY+'/') or row['image_offset']<0 or row['image_length']<=0:raise ValueError('Image must be package-local left camera')
        archive=str(folder/'images.tar')
        if archive not in self.image_archives:
            self.image_archives[archive]=open(archive,'rb')
            while len(self.image_archives)>2:self.image_archives.popitem(last=False)[1].close()
        self.image_archives.move_to_end(archive);payload=os.pread(self.image_archives[archive].fileno(),row['image_length'],row['image_offset'])
        if len(payload)!=row['image_length']:raise ValueError('Truncated image payload')
        with Image.open(io.BytesIO(payload)) as im:
            rgb=im.convert('RGB');size=self.config['image_size'];images=[rgb.resize((size,size))]
        name,details,instruction=task_condition(self.task_metadata[shard],row)
        return {'instruction':instruction,'task_name':name,'task_details':details,'subtask':row['subtask'],'images':images,'state':torch.from_numpy(self.state_normalizer.encode(state)),'action':torch.from_numpy(self.normalizer.encode(delta,mask)),'action_mask':torch.from_numpy(mask),'package':row['source_package'],'timestamp':row['timestamp'],'representation':self.representation,'action_delta_mode':self.action_delta_mode,'action_coordinate_indices':None,**metadata}
    def __getstate__(self):
        s=self.__dict__.copy()
        for k in ['tables','task_metadata','actions','image_archives']:s[k]=OrderedDict()
        return s
    def __del__(self):
        for a in getattr(self,'actions',{}).values():a.close()
        for f in getattr(self,'image_archives',{}).values():f.close()
