"""Metric actions in the LEFT camera frame fixed at observation time."""
import numpy as np

REPRESENTATION = 'bimanual_observation_fixed_left_camera_delta_v1'
GT_REPRESENTATION = 'bimanual_observation_fixed_left_camera_xyz_v1'
STATE_REPRESENTATION = 'bimanual_left_camera_xyz126_v1'
ACTION_DIM = STATE_DIM = 126
LEFT_CAMERA_KEY = 'base_0_camera/rgb/image'
OBSERVATION_DELTA = 'observation'
PREVIOUS_FRAME_DELTA = 'previous_frame'
ABSOLUTE_CAMERA = 'absolute'
ABSOLUTE_REPRESENTATION = 'bimanual_observation_fixed_left_camera_absolute_v1'


def validate_delta_mode(mode):
    if mode not in (OBSERVATION_DELTA, PREVIOUS_FRAME_DELTA, ABSOLUTE_CAMERA):
        raise ValueError(f'Unknown action_delta_mode: {mode}')
    return mode


def camera_deltas(state, future, mode=OBSERVATION_DELTA):
    validate_delta_mode(mode)
    state = np.asarray(state, dtype=np.float64).reshape(ACTION_DIM)
    future = np.asarray(future, dtype=np.float64).reshape(-1, ACTION_DIM)
    if mode == ABSOLUTE_CAMERA:
        return future.copy()
    previous = state[None] if mode == OBSERVATION_DELTA else np.concatenate((state[None], future[:-1]), axis=0)
    return future - previous


def restore_camera_positions(delta, anchor, mode=OBSERVATION_DELTA):
    """Decode [..., H, 126]; absolute mode returns XYZ without adding the hand anchor."""
    validate_delta_mode(mode)
    delta, anchor = np.asarray(delta), np.asarray(anchor)
    if delta.ndim < 2 or delta.shape[-1] != ACTION_DIM or anchor.shape != delta.shape[:-2] + (ACTION_DIM,):
        raise ValueError('Expected delta [..., H, 126] and matching current anchor [..., 126]')
    if mode == ABSOLUTE_CAMERA:
        return delta.copy()
    displacement = np.cumsum(delta, axis=-2) if mode == PREVIOUS_FRAME_DELTA else delta
    return displacement + anchor[..., None, :]


def rotation_from_pose(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Invalid observation camera pose')
    q = pose[3:]; norm = np.linalg.norm(q)
    if abs(norm - 1) > 1e-3:
        raise ValueError('Nonunit camera quaternion')
    x, y, z, w = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def encode_camera_gt(state, future, pose, action_delta_mode=OBSERVATION_DELTA):
    state = np.asarray(state, dtype=np.float64).reshape(ACTION_DIM)
    future = np.asarray(future, dtype=np.float64).reshape(-1, ACTION_DIM)
    if not np.isfinite(state).all() or not np.isfinite(future).all():
        raise ValueError('Nonfinite left-camera GT')
    R = rotation_from_pose(pose)
    anchor_world = state.reshape(-1, 3) @ R.T + np.asarray(pose)[:3]
    return camera_deltas(state, future, action_delta_mode), state, {
        'anchor_world': anchor_world.reshape(ACTION_DIM),
        'anchor_camera': state.copy(), 'camera_pose_world': np.asarray(pose).copy(),
        'camera_rotation': R,
    }


def decode_delta(delta, anchor_world, camera_rotation, action_delta_mode=OBSERVATION_DELTA, camera_translation=None):
    delta = np.asarray(delta, dtype=np.float64)
    anchor = np.asarray(anchor_world, dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != anchor.size or anchor.size % 3:
        raise ValueError('Delta and anchor dimensions disagree')
    R = np.asarray(camera_rotation, dtype=np.float64)
    if R.shape != (3, 3): raise ValueError('Invalid camera rotation')
    validate_delta_mode(action_delta_mode)
    if action_delta_mode == ABSOLUTE_CAMERA:
        translation = np.asarray(camera_translation, dtype=np.float64)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError('Absolute camera decoding requires observation camera translation')
        return (delta.reshape(len(delta), -1, 3) @ R.T + translation).reshape(delta.shape)
    if action_delta_mode == PREVIOUS_FRAME_DELTA:
        delta = np.cumsum(delta, axis=0)
    return (delta.reshape(len(delta), -1, 3) @ R.T + anchor.reshape(-1, 3)).reshape(delta.shape)


class CameraNormalizer:
    def __init__(self, stats, kind='action', action_delta_mode=OBSERVATION_DELTA):
        self.stats, self.kind = stats, kind
        expected = ABSOLUTE_REPRESENTATION if action_delta_mode == ABSOLUTE_CAMERA else REPRESENTATION
        if stats.get('representation') != expected or stats.get('state_representation') != STATE_REPRESENTATION:
            raise ValueError('Left camera normalization representation mismatch')
        self.action_delta_mode = validate_delta_mode(action_delta_mode)
        if stats.get('action_delta_mode', OBSERVATION_DELTA) != self.action_delta_mode:
            raise ValueError('Action delta mode and normalization disagree; fit matching train-only statistics')
        if self.action_delta_mode == ABSOLUTE_CAMERA and (stats.get('action_clipping') is not False or stats.get('action_normalization') != 'minmax_0_1'):
            raise ValueError('Absolute actions require unclipped minmax_0_1 normalization')
        self.clip_action = kind == 'action' and self.action_delta_mode != ABSOLUTE_CAMERA
        self.offset = np.asarray(stats[kind+'_offset'], dtype=np.float64)
        self.scale = np.asarray(stats[kind+'_scale'], dtype=np.float64)
        if self.offset.shape != (126,) or self.scale.shape != (126,) or not np.isfinite(self.offset).all() or not np.all(np.isfinite(self.scale)&(self.scale>0)):
            raise ValueError('Invalid left camera normalization')
        self.low = self.offset if kind == "action" and self.action_delta_mode == ABSOLUTE_CAMERA else self.offset-self.scale
        self.high = self.offset+self.scale

    def encode(self, values, mask=None):
        result = (np.asarray(values, dtype=np.float64)-self.offset)/self.scale
        if self.clip_action: result = np.clip(result, -1, 1)
        if mask is not None: result = np.where(mask, result, 0)
        return result.astype(np.float32)

    def decode(self, values):
        return np.asarray(values)*self.scale+self.offset


def encode_world_window(anchor_world, future_world, pose, action_delta_mode=OBSERVATION_DELTA):
    """Encode live world observations with CURRENT pose; no future pose required."""
    R = rotation_from_pose(pose)
    anchor = np.asarray(anchor_world, dtype=np.float64).reshape(42,3)
    future = np.asarray(future_world, dtype=np.float64).reshape(-1,42,3)
    state = (anchor-np.asarray(pose)[:3])@R
    targets = (future-np.asarray(pose)[:3])@R
    return encode_camera_gt(state, targets, pose, action_delta_mode)
