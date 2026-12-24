"""Future camera motion in the observation camera frame, not action targets.

T_world_camera uses xyzw quaternions. Six-dimensional rotation features are
the first two columns minus the corresponding columns of identity. A fixed
camera has zero features regardless of its world pose. No per-window scaling.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

VERSION = 'future_camera_observation_anchor_residual6d_v2_complete'
KEYS = ('head_motion', 'head_time')
IDENTITY_SIX = np.array([1., 0., 0., 0., 1., 0.])


def resolve_path(value):
    return Path(value).expanduser().resolve(strict=True)


def rotations(quaternions):
    q = np.asarray(quaternions, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1)
    if q.shape[-1] != 4 or not np.isfinite(q).all() or np.any(np.abs(norm-1) > .01):
        raise ValueError('Invalid camera quaternion')
    x, y, z, w = np.moveaxis(q/norm[..., None], -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=-1).reshape(*q.shape[:-1], 3, 3)


def encode_head_motion(poses, times, valid, translation_scale=.03, rotation_scale=.1):
    """Encode [...,33,7] to [...,32,9]; fail on unavailable ground truth."""
    p, t, valid = np.asarray(poses, dtype=np.float64), np.asarray(times, dtype=np.float64), np.asarray(valid, dtype=bool)
    if (p.shape[-2:] != (33,7) or t.shape != p.shape[:-1] or valid.shape != t.shape
            or not np.isfinite(p).all() or not np.isfinite(t).all() or not valid.all()
            or np.any(np.diff(t, axis=-1) <= 0)):
        raise ValueError('Head motion requires 33 finite, valid, time-aligned poses')
    if not all(np.isfinite(x) and x > 0 for x in (translation_scale, rotation_scale)):
        raise ValueError('Head motion scales must be finite and positive')
    r = rotations(p[...,3:])
    rt = np.swapaxes(r[...,0,:,:], -1, -2)
    dp = np.einsum('...ij,...kj->...ki', rt, p[...,1:,:3]-p[...,:1,:3])
    dr = rt[...,None,:,:] @ r[...,1:,:,:]
    six = np.swapaxes(dr[...,:,:2], -1, -2).reshape(*dp.shape[:-1], 6)
    features = np.concatenate([dp/translation_scale, (six-IDENTITY_SIX)/rotation_scale], axis=-1)
    # Algebraic zero may have float64 roundoff; make exact static windows exact zero.
    features[np.abs(features) < 1e-12] = 0.
    return {'head_motion': features.astype(np.float32),
            'head_time': (t[...,1:]-t[...,:1]).astype(np.float32)}


def read_native_head(source):
    source = resolve_path(source)
    info = json.loads((source/'meta/info.json').read_text())
    episodes = pq.read_table(source/'meta/episodes.parquet', use_threads=False).to_pylist()
    if len(episodes) != 1:
        raise ValueError('Expected one source episode')
    ep = episodes[0]
    annotation = source/info['data_path'].format(chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])
    table = pq.read_table(annotation, columns=['episode_index', 'timestamp', 'head/pose', 'head/valid'], use_threads=False)
    table = table.filter(pc.equal(table['episode_index'], ep['episode_index']))
    raw = table['head/pose'].to_pylist()
    poses = np.full((len(raw),7), np.nan, dtype=np.float64)
    for i, pose in enumerate(raw):
        if pose is not None and len(pose) == 7:
            poses[i] = pose
    return (poses,
            np.asarray(table['timestamp'].to_pylist(), dtype=np.float64),
            np.asarray(table['head/valid'].to_pylist(), dtype=bool))


def row_condition(row, native, config, stored_pose=None):
    poses, timestamps, valid = native
    indices = np.asarray([row['observation_row']] + row['action_source_rows'], dtype=np.int64)
    expected = np.asarray([row['timestamp']] + row['action_timestamps'], dtype=np.float64)
    if (indices.shape != (33,) or indices[0] < 0 or indices[-1] >= len(poses)
            or not np.array_equal(indices, indices[0]+np.arange(33))):
        raise ValueError('Head indices must be observation plus next 32 source frames')
    if not np.allclose(timestamps[indices], expected, atol=1e-8, rtol=0):
        raise ValueError('Head and action/image timestamps disagree')
    if stored_pose is not None:
        stored = np.asarray(stored_pose)
        if (not np.allclose(stored[:3], poses[indices[0],:3], atol=1e-5, rtol=1e-6)
                or not np.allclose(rotations(stored[3:]), rotations(poses[indices[0],3:]), atol=1e-5, rtol=0)):
            raise ValueError('Source head pose disagrees with stored observation camera')
    return encode_head_motion(poses[indices], timestamps[indices], valid[indices],
                              config.get('translation_scale', .03), config.get('rotation_scale', .1))


def cache_relative_path(shard):
    p = Path(shard)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Head cache key must be package-relative')
    return p.with_name('head_motion.npz')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()
