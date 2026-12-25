"""Native-frame head stability for robot manipulation training windows."""
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


def load_native_head(source_package,source_rows,timestamps,cache_path):
    """Read annotations once; images and source videos are never decoded here."""
    source=Path(source_package);cache=Path(cache_path)
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            assert str(z['source'])==str(source)
            np.testing.assert_array_equal(z['source_rows'],source_rows)
            np.testing.assert_allclose(z['timestamps'],timestamps,atol=1e-9,rtol=0)
            return z['head_pose'],z['head_valid']
    info=json.loads((source/'meta/info.json').read_text())
    episodes=pq.read_table(source/'meta/episodes.parquet').to_pylist()
    assert len(episodes)==1
    ep=episodes[0]
    annotation=source/info['data_path'].format(chunk_index=ep['data/chunk_index'],file_index=ep['data/file_index'])
    table=pq.read_table(annotation,columns=['episode_index','timestamp','head/pose','head/valid'])
    table=table.filter(pc.equal(table['episode_index'],ep['episode_index']))
    all_times=np.asarray(table['timestamp'].to_pylist(),dtype=np.float64)
    np.testing.assert_allclose(all_times[source_rows],timestamps,atol=1e-9,rtol=0)
    poses=np.asarray(table['head/pose'].to_pylist(),dtype=np.float64)[source_rows]
    valid=np.asarray(table['head/valid'].to_pylist(),dtype=bool)[source_rows]
    cache.parent.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_name(cache.stem+'.tmp.npz')
    np.savez_compressed(temporary,source=str(source),source_rows=source_rows,timestamps=timestamps,
                        head_pose=poses,head_valid=valid)
    os.replace(temporary,cache)
    return poses,valid


def head_motion_limits(policy):
    """Use the same limits for extraction and snapshot validation. Null disables a speed check."""
    limits = {
        'translation': policy['maximum_translation_m'],
        'rotation': np.deg2rad(policy['maximum_rotation_degrees']),
    }
    if policy['maximum_linear_speed_m_s'] is not None:
        limits['speed'] = policy['maximum_linear_speed_m_s']
    if policy['maximum_angular_speed_degrees_s'] is not None:
        limits['angular_speed'] = np.deg2rad(policy['maximum_angular_speed_degrees_s'])
    return limits


def stationary_head_flags(poses,valid,times,anchors,targets,policy):
    indices=np.concatenate([np.asarray(anchors)[:,None],targets],axis=1)
    windows=np.asarray(poses)[indices]
    valid=np.asarray(valid)[indices]
    quaternion=windows[:,:,3:]
    lengths=np.linalg.norm(quaternion,axis=-1)
    finite=np.isfinite(windows).all((1,2))
    unit=(np.abs(lengths-1)<.01).all(1)
    q=quaternion/np.maximum(lengths[:,:,None],1e-12)
    translation=np.linalg.norm(windows[:,:,:3]-windows[:,:1,:3],axis=-1).max(1)
    dot=np.sum(q*q[:,:1],axis=-1)
    rotation=(2*np.arccos(np.clip(np.abs(dot),0,1))).max(1)
    dt=np.diff(np.asarray(times)[indices],axis=1)
    speed=(np.linalg.norm(np.diff(windows[:,:,:3],axis=1),axis=-1)/np.maximum(dt,1e-8)).max(1)
    adjacent_dot=np.sum(q[:,1:]*q[:,:-1],axis=-1)
    angular_speed=(2*np.arccos(np.clip(np.abs(adjacent_dot),0,1))/np.maximum(dt,1e-8)).max(1)
    flags={'native_head_invalid':~finite|~unit|~valid.all(1)|(dt<=0).any(1)|~np.isfinite(dt).all(1)}
    metrics = dict(translation=translation, rotation=rotation, speed=speed, angular_speed=angular_speed)
    for name, limit in head_motion_limits(policy).items():
        flag = 'head_linear_speed' if name == 'speed' else 'head_' + name
        flags[flag] = metrics[name] > limit
    return flags, metrics
