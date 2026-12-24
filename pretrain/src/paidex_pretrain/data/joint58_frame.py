"""WuJi B: absolute58 state with absolute58 or observed-t0 delta actions.

Each hand action: camera XYZ difference, six(R0.T @ Rt)-six(I), and
20 direct joint-coordinate differences (rad). Never wrap or accumulate joints.
State = absolute58 at t0; original camera XYZ126 remains decode metadata.
"""
import numpy as np

from .joint_geometry.absolute20 import state_frame, rotation_to_six, six_to_rotation
from .wuji_geometry import angle20 as geometry
from .wuji_geometry import chain20

VERSION = 'absolute_wrist_eef6d_wuji_state_anglefirst_B_v1'
STATE_REPRESENTATION = 'wuji_B_absolute58_v1'
STATE_DIM = 58

REPRESENTATION = 'bimanual_wuji_joint58_observation_delta_B_v1'
ABSOLUTE_REPRESENTATION = 'bimanual_wuji_joint58_absolute_B_v1'
STORAGE_FORMAT = 'fused_left_camera_wuji_B_v1'
ROTATION_CONVENTION = 'six_columns_R0_transpose_Rt_minus_identity'
ABSOLUTE_ROTATION_CONVENTION = 'six_columns_absolute_camera_rotation'
IDENTITY_SIX = np.array([1., 0., 0., 0., 1., 0.])


def state_hands(state):
    state = np.asarray(state, dtype=np.float64)
    if state.shape[-1:] == (126,):
        state = state.reshape(*state.shape[:-1], 2, 21, 3)
    if state.shape[-3:] != (2, 21, 3) or not np.isfinite(state).all():
        raise ValueError('Expected finite state [...,126] or [...,2,21,3]')
    return state


def observation_anchor(state):
    """Compute t0's absolute58 from observed XYZ, never from future action[0]."""
    state = state_hands(state)
    cal = geometry.calibrate(state, sides=['left', 'right'])
    action = np.concatenate([state[..., 0, :], rotation_to_six(state_frame(state)),
                             cal['state_angles_B']], axis=-1)
    return action.reshape(*state.shape[:-3], 58)


def _pair(actions, anchor):
    actions, anchor = np.asarray(actions, dtype=np.float64), np.asarray(anchor, dtype=np.float64)
    if (actions.ndim < 2 or actions.shape[-1] != 58
            or anchor.shape != actions.shape[:-2] + (58,)
            or not np.isfinite(actions).all() or not np.isfinite(anchor).all()):
        raise ValueError('Expected finite actions [...,H,58] and anchor [...,58]')
    return (actions.reshape(*actions.shape[:-1], 2, 29),
            anchor.reshape(*anchor.shape[:-1], 2, 29)[..., None, :, :])


def absolute_to_delta(actions, anchor):
    a, b = _pair(actions, anchor)
    result = a - b
    r0, rt = six_to_rotation(b[..., 3:9]), six_to_rotation(a[..., 3:9])
    result[..., 3:9] = rotation_to_six(np.swapaxes(r0, -1, -2) @ rt) - IDENTITY_SIX
    return result.reshape(*result.shape[:-2], 58)


def restore_absolute(delta, anchor):
    """Recover absolute58 independently at every timestep (no cumsum)."""
    d, b = _pair(delta, anchor)
    result = d + b
    relative = six_to_rotation(d[..., 3:9] + IDENTITY_SIX)
    result[..., 3:9] = rotation_to_six(six_to_rotation(b[..., 3:9]) @ relative)
    return result.reshape(*result.shape[:-2], 58)


def encode_joint58(state, actions):
    state = state_hands(state)
    anchor = observation_anchor(state)
    delta = absolute_to_delta(actions, anchor)
    xyz = state.reshape(*state.shape[:-3], 126)
    return delta, anchor.copy(), {'anchor_joint58': anchor, 'anchor_camera': xyz.copy()}


def encode_absolute_joint58(state, actions):
    """Keep stored B labels unchanged; condition on the absolute t0 state."""
    state = state_hands(state)
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim < 2 or actions.shape[-1] != 58 or not np.isfinite(actions).all():
        raise ValueError('Expected finite absolute actions [...,H,58]')
    anchor = observation_anchor(state)
    xyz = state.reshape(*state.shape[:-3], 126)
    return actions.copy(), anchor.copy(), {'anchor_joint58': anchor, 'anchor_camera': xyz.copy()}


def restore_keypoints(delta, state):
    """Decode to [...,H,2,21,3]; geometry fixes t0 bone lengths/root positions."""
    state = state_hands(state)
    actions = restore_absolute(delta, observation_anchor(state))
    return decode_absolute(state, actions)


def decode_absolute(state, actions):
    """B-label FK in the observation-fixed camera, anchored by raw t0 geometry."""
    state = state_hands(state)[..., None, :, :, :]
    actions = np.asarray(actions).reshape(*np.shape(actions)[:-1], 2, 29)
    cal = chain20.calibrate_geometry(state, sides=['left', 'right'])
    local = geometry.decode_absolute(cal, actions[..., 9:])
    rotation = six_to_rotation(actions[..., 3:9]) @ np.swapaxes(state_frame(state), -1, -2)
    return (local-state[..., 0:1, :]) @ np.swapaxes(rotation, -1, -2) + actions[..., None, :3]


def encode_absolute_B(state, targets):
    """Reference encoder for equivalence tests; production reads stored B labels."""
    s = state_hands(state)[..., None, :, :, :]
    targets = np.asarray(targets, dtype=np.float64)
    aligned, pose, _ = geometry.align_wrist(s, targets)
    cal = geometry.calibrate(s, sides=['left', 'right'])
    encoded = geometry.encode_sequence(cal, aligned, variant='B', time_axis=-2)
    rotation = np.swapaxes(pose['row_rotation'], -1, -2) @ state_frame(s)
    return np.concatenate([targets[..., 0, :], rotation_to_six(rotation), encoded['angles']], axis=-1).reshape(*targets.shape[:-3], 58)


class Joint58Normalizer:
    """Independent affine statistics for 58D action and 58D state; no clipping.

    Statistics must match the configured action mode and use valid TRAIN rows.
    Offset/scale allow either symmetric or zero-one scaling without redefining
    the representation. Missing statistics are never replaced by old ones.
    """
    def __new__(cls, stats, kind='action'):
        if 'wrist_stepwise' in stats:
            from .wrist_stepwise import StepwiseWristNormalizer
            return StepwiseWristNormalizer(stats, kind)
        return super().__new__(cls)

    def __getnewargs__(self):
        # spawn/pickle must pass constructor arguments to the dispatching __new__.
        return self.stats, self.kind

    def __init__(self, stats, kind='action'):
        mode = stats.get('action_delta_mode')
        expected = ((REPRESENTATION, ROTATION_CONVENTION) if mode == 'observation'
                    else (ABSOLUTE_REPRESENTATION, ABSOLUTE_ROTATION_CONVENTION) if mode == 'absolute'
                    else (None, None))
        if (stats.get('representation') != expected[0]
                or stats.get('state_representation') != STATE_REPRESENTATION
                or stats.get('source_action_version') != VERSION
                or stats.get('rotation_delta_convention') != expected[1]
                or stats.get('action_clipping') is not False):
            raise ValueError('Joint58 normalization representation/convention mismatch')
        if kind not in ('state', 'action'):
            raise ValueError('Unknown normalization kind')
        self.stats, self.kind, self.action_delta_mode = stats, kind, mode
        self.offset = np.asarray(stats[kind + '_offset'], dtype=np.float64)
        self.scale = np.asarray(stats[kind + '_scale'], dtype=np.float64)
        dim = 58 if kind == 'action' else STATE_DIM
        if (self.offset.shape != (dim,) or self.scale.shape != (dim,)
                or not np.isfinite(self.offset).all()
                or not np.all(np.isfinite(self.scale) & (self.scale > 0))):
            raise ValueError(f'Invalid {kind} normalization: expected {dim} dimensions')
        self.low, self.high = self.offset - self.scale, self.offset + self.scale

    def encode(self, values, mask=None):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != self.offset.shape or not np.isfinite(values).all():
            raise ValueError('Invalid values for joint58 normalization')
        result = (values - self.offset) / self.scale
        if mask is not None:
            if np.shape(mask) != values.shape:
                raise ValueError('Normalization mask shape mismatch')
            result = np.where(mask, result, 0.)
        return result.astype(np.float32)

    def decode(self, values):
        values = np.asarray(values)
        if values.shape[-1:] != self.offset.shape:
            raise ValueError('Normalization decode dimension mismatch')
        return values * self.scale + self.offset
