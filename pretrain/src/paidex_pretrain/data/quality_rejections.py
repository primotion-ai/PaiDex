"""Auditable, sample-level exclusions for the existing image codec thresholds."""
import hashlib, math
from pathlib import Path

MIN_PSNR_DB=10.0
MAX_RGB_MAE=20.0

def quality_bad(mae, psnr):
 return not (math.isfinite(mae) and mae<=MAX_RGB_MAE and
             (psnr is None or (math.isfinite(psnr) and psnr>=MIN_PSNR_DB)))

def rejection(origin, split, error, source_rgb_sha256):
 return {'sample_id':origin['sample_id'],'source_gt_path':origin['gt_path'],
         'source_archive_row':int(origin['archive_row']),'split':split,
         'reason':'image_codec_quality','rgb_mae':error['mae'],
         'rgb_psnr_db':error['psnr'],'minimum_psnr_db':MIN_PSNR_DB,
         'maximum_rgb_mae':MAX_RGB_MAE,'source_rgb_sha256':source_rgb_sha256}

def validate_rejections(rows, job, image_inventory):
 packages={str(Path(p['relative'])/'gt.npz'):p for p in job['packages']}
 seen=set();counts={'train':0,'val':0,'unselected':0}
 for row in rows:
  gt=row['source_gt_path'];index=row['source_archive_row'];p=packages[gt]
  assert isinstance(index,int) and index>=0
  im=str(Path(gt).with_name('images.tar'))
  assert index<image_inventory[im]['rows']
  split='train' if p.get('train') and index in p['train']['row_indices'] else 'val' if p.get('val') and index in p['val']['row_indices'] else 'unselected'
  assert row['split']==split and row['reason']=='image_codec_quality'
  assert row['sample_id']==hashlib.sha256((gt+'|'+str(index)).encode()).hexdigest()
  assert row['sample_id'] not in seen;seen.add(row['sample_id'])
  assert quality_bad(row['rgb_mae'],row['rgb_psnr_db']),'Passing image cannot be excluded'
  counts[split]+=1
 return counts
