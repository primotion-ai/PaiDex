"""Shared inference/evaluation decode for legacy wrists and fixed left camera."""
import numpy as np
from .left_camera_frame import REPRESENTATION as CAMERA_REPRESENTATION, decode_delta as decode_camera
from .hand_frame import REPRESENTATION as WRIST_REPRESENTATION


def decode_actions(normalized, sample, normalizer):
    values = np.asarray(normalized)
    indices = sample.get('action_coordinate_indices')
    if indices is None:
        metric = normalizer.decode(values)
    else:
        indices = np.asarray(indices, dtype=np.int64)
        if values.shape[-1] != len(indices): raise ValueError('Selected action size mismatch')
        metric = values*normalizer.scale[indices]+normalizer.offset[indices]
    result = {'metric': metric}
    representation = sample.get('representation', 'absolute_world')
    if representation not in (CAMERA_REPRESENTATION, WRIST_REPRESENTATION):
        result['world'] = metric
        return result
    anchor = np.asarray(sample['anchor_world'])
    if indices is not None: anchor = anchor[indices]
    if representation == CAMERA_REPRESENTATION:
        result['world'] = decode_camera(metric, anchor, sample['camera_rotation'])
        state = np.asarray(sample['anchor_camera'])
        if indices is not None: state = state[indices]
        result['left_camera'] = metric+state[None]
    else:
        points = anchor.size//6
        delta = metric.reshape(-1,2,points,3)
        result['world'] = (np.einsum('hij,thkj->thki', np.asarray(sample['rotations']), delta)
            +anchor.reshape(2,points,3)).reshape(metric.shape)
    return result
