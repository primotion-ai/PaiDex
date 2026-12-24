"""Observed-t0 relative representation; never use future action[0] as anchor."""
import numpy as np
import torch
import torch.nn.functional as F

ABSOLUTE = 'bimanual_wuji_joint58_absolute_B_v1'
RELATIVE = 'bimanual_wuji_joint58_observation_delta_B_v1'
IDENTITY = [1., 0., 0., 0., 1., 0.]

def representation(mode):
    if mode not in ('absolute', 'relative_t0', 'relative_wrist_t0'): raise ValueError(mode)
    return ABSOLUTE if mode == 'absolute' else ('bimanual_wuji_joint58_relative_wrist_absolute_joint_B_v1' if mode == 'relative_wrist_t0' else RELATIVE)

def rotation(six):
    if isinstance(six, torch.Tensor):
        a = F.normalize(six[..., :3], dim=-1, eps=1e-8)
        b = six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a
        b = F.normalize(b, dim=-1, eps=1e-8)
        return torch.stack((a, b, torch.linalg.cross(a, b, dim=-1)), -1)
    a = six[..., :3] / np.maximum(np.linalg.norm(six[..., :3], axis=-1, keepdims=True), 1e-8)
    b = six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    return np.stack((a, b, np.cross(a, b)), -1)

def six(r):
    if isinstance(r, torch.Tensor): return torch.cat((r[..., :, 0], r[..., :, 1]), -1)
    return np.concatenate((r[..., :, 0], r[..., :, 1]), -1)

def transform(action, state, mode, inverse=False):
    if mode == 'absolute': return action
    if mode not in ('relative_t0', 'relative_wrist_t0'): raise ValueError(mode)
    if action.ndim < 2 or action.shape[-1] != 58 or state.shape != action.shape[:-2] + (58,):
        raise ValueError('Expected action [...,32,58], observed state [...,58]')
    a = action.reshape(*action.shape[:-1], 2, 29)
    s = state.reshape(*state.shape[:-1], 1, 2, 29)
    is_torch = isinstance(action, torch.Tensor)
    identity = action.new_tensor(IDENTITY) if is_torch else np.asarray(IDENTITY, dtype=action.dtype)
    out = (a + s if inverse else a - s).clone() if is_torch else (a + s if inverse else a - s).copy()
    r0 = rotation(s[..., 3:9])
    if inverse:
        out[..., 3:9] = six(r0 @ rotation(a[..., 3:9] + identity))
    else:
        rt = rotation(a[..., 3:9])
        r0t = r0.transpose(-1, -2) if is_torch else np.swapaxes(r0, -1, -2)
        out[..., 3:9] = six(r0t @ rt) - identity
    if mode == 'relative_wrist_t0': out[..., 9:] = a[..., 9:]
    return out.reshape(action.shape)
