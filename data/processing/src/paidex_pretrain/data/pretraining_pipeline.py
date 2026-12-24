"""Reusable robot-pretraining pipeline, independent of the training launcher.

Existing PNG/TAR packages -> frozen metadata -> native-frame motion/head QC ->
train-only q01/q99 -> filtered manifests -> full-index integrity validation.
An optional extraction configuration runs the existing 5-fps PNG/TAR extractor
first. No subtask labels are randomly discarded in this pipeline.

Example:
python -m paidex_pretrain.data.pretraining_pipeline --data-root /path/extracted \
  --output /path/robot_snapshot --motion-policy /path/motion_filter_strict.json \
  --workers 64
"""
import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import quality_snapshot
from .prepare import split_for


def validate_snapshot(output):
    output=Path(output)
    report=json.loads((output/'report.json').read_text())
    snapshot=json.loads((output/'snapshot.json').read_text())
    stats=json.loads((output/'normalization.json').read_text())
    assert report['status']=='ready' and report['source_dataset_modified'] is False
    assert stats['fit_split']=='train'
    for name in ('action_q01','action_q99','action_scale','state_scale'):
        assert np.isfinite(stats[name]).all(),name
    assert np.all(np.asarray(stats['action_q99'])>=stats['action_q01'])
    assert np.all(np.asarray(stats['action_scale'])>0) and np.all(np.asarray(stats['state_scale'])>0)
    packages={p['key']:p for p in snapshot['packages']}
    groups={};seen=set();counts={}
    for split in ('train','val'):
        count=0
        with (output/f'{split}.jsonl').open() as handle:
            for line in handle:
                row=json.loads(line);key=Path(row['shard']).parts[1]
                assert key not in seen;seen.add(key)
                item=packages[key];indices=row['row_indices']
                assert indices and len(indices)==row['length']
                assert indices[0]>=0 and indices[-1]<item['samples']
                assert np.all(np.diff(indices)>0)
                assert split==item['split']==split_for(Path(item['source']).name,.05)
                name=Path(item['source']).name
                group='session_'+name.split('_')[1] if name.startswith('session_') else name.split('_task_')[0]
                assert groups.setdefault(group,split)==split
                count+=row['length']
        counts[split]=count
    assert sum(counts.values())==report['kept_windows'] and min(counts.values())>0
    quiet=snapshot['policy'].get('strict_window_filter',{}).get('stationary_head')
    if quiet:
        peaks=report['kept_head_motion_max']
        limits=dict(translation=quiet['maximum_translation_m'],rotation=np.deg2rad(quiet['maximum_rotation_degrees']),
                    speed=quiet['maximum_linear_speed_m_s'],angular_speed=np.deg2rad(quiet['maximum_angular_speed_degrees_s']))
        for name,limit in limits.items():assert peaks[name]<=limit+1e-6,(name,peaks[name],limit)
    result=dict(status='passed',train_windows=counts['train'],val_windows=counts['val'],
                disjoint_session_groups=len(groups),head_motion_limits_verified=bool(quiet),
                subtask_labels_preserved=True,validation_time=time.time())
    (output/'validation.json').write_text(json.dumps(result,indent=2))
    return result


def run_pipeline(args):
    root=Path(args.data_root).resolve();output=Path(args.output).resolve()
    if args.validate_only:
        print(json.dumps(validate_snapshot(output),indent=2));return
    if root==output or root in output.parents:
        raise ValueError('Store derived indices separately from extracted packages')
    if (output/'report.json').exists():
        raise ValueError('A frozen snapshot already exists; use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.extract_config:
            stop=root/'STOP'
            if stop.exists():
                if not args.resume_extraction:raise ValueError('STOP exists; explicitly pass --resume-extraction to resume raw extraction')
                stop.unlink()
            subprocess.run([sys.executable,'-m','paidex_pretrain.data.parallel_extract','--config',args.extract_config,
                            '--output',str(root),'--workers',str(args.workers)],check=True)
        policy=Path(args.motion_policy).resolve() if args.motion_policy else None
        provenance=dict(data_root=str(root),output=str(output),motion_policy=str(policy) if policy else None,
                        workers=args.workers,quantile_rows=args.quantile_rows,started_at=time.time(),
                        source_images_reencoded=bool(args.extract_config),preprocessing_subtask_dropout=0,
                        sampling=dict(image_fps=5,action_frames=32,prior_frames=4,future_extra_frames=0),
                        argv=sys.argv)
        (output/'pipeline.json').write_text(json.dumps(provenance,indent=2))
        # A local consistent SQLite backup avoids random reads of the large NAS
        # database while preserving a committed, immutable metadata snapshot.
        with tempfile.TemporaryDirectory(prefix='paidex-data-pipeline-') as temporary:
            database=Path(temporary)/'progress.sqlite'
            with sqlite3.connect(f'file:{root}/progress.sqlite?mode=ro',uri=True) as source,sqlite3.connect(database) as target:
                source.backup(target,pages=4096)
            quality_snapshot.main(SimpleNamespace(data_root=str(root),output=str(output),workers=args.workers,
                quantile_rows=args.quantile_rows,normalization_from=None,reuse_quality=None,
                progress_db=str(database),motion_policy=str(policy) if policy else None))
        validation=validate_snapshot(output)
        provenance.update(completed_at=time.time(),validation=validation)
        (output/'pipeline.json').write_text(json.dumps(provenance,indent=2))
        print(json.dumps(validation,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--motion-policy')
    parser.add_argument('--workers',type=int,default=64)
    parser.add_argument('--quantile-rows',type=int,default=2500000)
    parser.add_argument('--extract-config')
    parser.add_argument('--resume-extraction',action='store_true')
    parser.add_argument('--validate-only',action='store_true')
    run_pipeline(parser.parse_args())


if __name__=='__main__':main()
