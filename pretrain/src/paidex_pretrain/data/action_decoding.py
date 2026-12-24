"""Shared inference/evaluation decode for legacy wrists and fixed left camera."""
import numpy as np
from .left_camera_frame import REPRESENTATION as CAMERA_REPRESENTATION, decode_delta as decode_camera, OBSERVATION_DELTA, PREVIOUS_FRAME_DELTA, validate_delta_mode, ABSOLUTE_CAMERA, ABSOLUTE_REPRESENTATION
from .hand_frame import REPRESENTATION as WRIST_REPRESENTATION


def decode_actions(normalized, sample, normalizer):
    values = np.asarray(normalized)
    if sample.get('head_prediction'):
        if values.shape[-1] != 67:raise ValueError('Joint67 prediction must contain hand58 then head9')
        from .joint58_frame import six_to_rotation
        hand=decode_actions(values[...,:58],{**sample,'head_prediction':False},normalizer)
        head=values[...,58:]
        hand.update(head_translation_relative_t0_m=head[...,:3]*.03,
                    head_rotation_relative_t0=six_to_rotation(head[...,3:]*.1+np.array([1,0,0,0,1,0])))
        return hand
    indices = sample.get('action_coordinate_indices')
    if indices is None:
        metric = normalizer.decode(values)
    else:
        indices = np.asarray(indices, dtype=np.int64)
        if values.shape[-1] != len(indices): raise ValueError('Selected action size mismatch')
        metric = values*normalizer.scale[indices]+normalizer.offset[indices]
    result = {'metric': metric}
    representation = sample.get('representation', 'absolute_world')
    from .joint58_frame import REPRESENTATION as WUJI, ABSOLUTE_REPRESENTATION as WUJI_ABS, restore_absolute, restore_keypoints, decode_absolute
    if representation in (WUJI, WUJI_ABS):
        mode = 'observation' if representation == WUJI else 'absolute'
        if sample.get('action_delta_mode') != mode or getattr(normalizer, 'action_delta_mode', mode) != mode:
            raise ValueError('Joint58 action mode/normalization mismatch')
        result['absolute_joint58'] = restore_absolute(metric, sample['anchor_joint58']) if mode == 'observation' else metric
        result['left_camera'] = (restore_keypoints(metric, sample['anchor_camera']) if mode == 'observation'
                                 else decode_absolute(sample['anchor_camera'], metric)).reshape(*metric.shape[:-1], 126)
        result['action_delta_mode'] = mode
        return result
    if representation not in (CAMERA_REPRESENTATION, ABSOLUTE_REPRESENTATION, WRIST_REPRESENTATION):
        result['world'] = metric
        return result
    anchor = np.asarray(sample['anchor_world'])
    if indices is not None: anchor = anchor[indices]
    if representation in (CAMERA_REPRESENTATION, ABSOLUTE_REPRESENTATION):
        mode=validate_delta_mode(sample.get('action_delta_mode',OBSERVATION_DELTA))
        if mode != getattr(normalizer,'action_delta_mode',OBSERVATION_DELTA):
            raise ValueError('Sample delta mode and normalization disagree')
        if (mode == ABSOLUTE_CAMERA) != (representation == ABSOLUTE_REPRESENTATION):
            raise ValueError('Sample representation and action mode disagree')
        result['action_delta_mode']=mode
        result['world'] = decode_camera(metric, anchor, sample['camera_rotation'],mode, camera_translation=np.asarray(sample['camera_pose_world'])[:3] if mode==ABSOLUTE_CAMERA else None)
        state = np.asarray(sample['anchor_camera'])
        if indices is not None: state = state[indices]
        displacement=np.cumsum(metric,axis=0) if mode==PREVIOUS_FRAME_DELTA else metric
        result['left_camera'] = metric if mode==ABSOLUTE_CAMERA else displacement+state[None]
    else:
        points = anchor.size//6
        delta = metric.reshape(-1,2,points,3)
        result['world'] = (np.einsum('hij,thkj->thki', np.asarray(sample['rotations']), delta)
            +anchor.reshape(2,points,3)).reshape(metric.shape)
    return result
