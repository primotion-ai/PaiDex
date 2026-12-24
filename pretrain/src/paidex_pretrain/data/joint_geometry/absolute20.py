"""Absolute 58D bimanual action, with the verified state-calibrated geometry20.

Per hand: wrist XYZ (m), first two COLUMNS of absolute rotation, then five
[azimuth, root_bend, signed_middle_bend, signed_distal_bend] groups (rad).
State remains raw observation-camera keypoints. Absolute angles are defined in
the chunk calibration, not a universal anatomical joint coordinate system.
"""
import numpy as np
from . import geometry20 as g
from .wrist_frame import to_state_wrist_frame

VERSION = 'absolute_wrist_rotation6_rootpolar_signed20_v1'


def state_frame(state):
    p = np.asarray(state, dtype=np.float64)
    p = p-p[..., 0:1, :]
    x = g._unit(p[..., 17, :]-p[..., 5, :])
    y = p[..., 9, :]-np.sum(p[..., 9, :]*x, axis=-1, keepdims=True)*x
    if np.any(np.linalg.norm(y, axis=-1) <= 1e-12):
        raise ValueError('Degenerate state hand orientation')
    y = g._unit(y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def rotation_to_six(c):
    return np.concatenate([c[..., :, 0], c[..., :, 1]], axis=-1)


def six_to_rotation(six):
    six = np.asarray(six, dtype=np.float64)
    a, b = six[..., :3], six[..., 3:]
    if not np.isfinite(six).all() or np.any(np.linalg.norm(a, axis=-1) <= 1e-12):
        raise ValueError('Invalid first rotation column')
    a = g._unit(a)
    b = b-np.sum(a*b, axis=-1, keepdims=True)*a
    if np.any(np.linalg.norm(b, axis=-1) <= 1e-12):
        raise ValueError('Degenerate rotation columns')
    b = g._unit(b)
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def encode_absolute(state, target):
    """Broadcast (...,21,3) inputs to (...,29); no future cumulative sum."""
    state = np.asarray(state, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    aligned, transform, pose_diag = to_state_wrist_frame(state, target)
    encoded = g.encode_delta(state, aligned, mode='signed', root_relative=True)
    cal, diag = encoded['calibration'], encoded['diagnostics']
    z = cal['root_directions']
    x, y, fallback, bad = g._basis(z, cal['palm_normal'][..., None, :], cal['palm_lateral'][..., None, :])
    if np.any(bad):
        raise ValueError('Invalid absolute angle reference')
    u = diag['normalized_first_directions']
    ux, uy = np.sum(u*x, axis=-1), np.sum(u*y, axis=-1)
    radial = np.hypot(ux, uy)
    phi = np.arctan2(uy, ux)
    phi = np.where(radial <= 8*np.finfo(float).eps, 0., phi)
    theta = np.arctan2(np.linalg.norm(np.cross(z,u),axis=-1), np.sum(z*u,axis=-1))
    fingers = np.concatenate([phi[...,None], theta[...,None], diag['target_signed_bends']], axis=-1)
    c = np.swapaxes(transform['row_rotation'], -1, -2) @ state_frame(state)
    action = np.concatenate([target[...,0,:], rotation_to_six(c), fingers.reshape(*fingers.shape[:-2],20)], axis=-1)
    return {'action':action, 'diagnostics':diag, 'pose_diagnostics':pose_diag,
            'azimuth_near_pole':radial < np.sin(np.deg2rad(1.)),
            'azimuth_pole_singular':radial <= 8*np.finfo(float).eps,
            'absolute_basis_fallback':fallback, 'delta_reference':encoded['q']}


def decode_absolute(state, action):
    state = np.asarray(state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    if action.shape[-1] != 29 or not np.isfinite(action).all():
        raise ValueError('Expected finite (...,29) action')
    cal = g.calibrate(state)
    z = cal['root_directions']
    x,y,_,bad = g._basis(z,cal['palm_normal'][...,None,:],cal['palm_lateral'][...,None,:])
    if np.any(bad):
        raise ValueError('Invalid absolute angle reference')
    a = action[...,9:].reshape(*action.shape[:-1],5,4)
    phi,theta = a[...,0],a[...,1]
    u = np.cos(theta)[...,None]*z + np.sin(theta)[...,None]*(np.cos(phi)[...,None]*x+np.sin(phi)[...,None]*y)
    swing,_,_,_ = g._swing_encode(cal,u)
    q = np.concatenate([swing,a[...,2:]-cal['beta0_signed']],axis=-1).reshape(*a.shape[:-2],20)
    local = g.decode_calibrated(cal,q,mode='signed')
    c = six_to_rotation(action[...,3:9]) @ np.swapaxes(state_frame(state),-1,-2)
    return (local-state[...,0:1,:]) @ np.swapaxes(c,-1,-2)+action[...,None,:3]
