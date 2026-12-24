"""State-fixed bones, explicit abduction + three relative flexions per finger.

Angles are radians; points end in (21, 3). Leading dimensions broadcast: use
state[:, None] for targets [batch, time, 21, 3]. Finger order is thumb, index,
middle, ring, little. Absolute 20D and delta 20D are distinct APIs.

This version preserves the magnitudes of the two adjacent active-bone bends,
including off-plane inputs. It discards their off-plane bending directions.
MCP flexion is defined by the supplied frame, not by wrist-root-bone angle.
No URDF, limits, IK, clipping, or temporal smoothing is used.
"""
import numpy as np

VERSION = 'explicit_abduction_relative_flexion_bend_preserve_v1'
ROOTS = np.array([1, 5, 9, 13, 17])
TIPS = ROOTS + 3
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
ANGLE_NAMES = tuple(f'{f}.{a}' for f in FINGERS
                    for a in ('abduction', 'mcp_flexion', 'pip_flexion', 'dip_flexion'))


def _points(points):
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-2:] != (21, 3) or not np.isfinite(points).all():
        raise ValueError('Expected finite (..., 21, 3) points')
    return points


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length <= 1e-12):
        raise ValueError('Zero/degenerate bone or reference-frame vector')
    return v / length


def _bones(points):
    chain = points[..., 1:, :].reshape(*points.shape[:-2], 5, 4, 3)
    return np.diff(chain, axis=-2)


def _bend(directions):
    a, b = directions[..., :-1, :], directions[..., 1:, :]
    cross = np.cross(a, b)
    return np.arctan2(np.linalg.norm(cross, axis=-1), np.sum(a*b, axis=-1))


def calibrate(state, frames=None):
    """Freeze wrist, five roots, 15 lengths and five orthonormal frames.

    Default z is the state palm normal; y is each wrist-to-root ray projected
    onto that palm plane; x=y cross z. Frame columns are [x,y,z] in point axes.
    Optional frames (...,5,3,3) override these geometric references (especially
    useful for the thumb). They are NOT anatomically calibrated by default.
    """
    state = _points(state)
    directions = _unit(_bones(state))
    lengths = np.linalg.norm(_bones(state), axis=-1)
    root_rays = state[..., ROOTS, :] - state[..., 0:1, :]
    _unit(root_rays)
    if frames is None:
        lateral = _unit(state[..., 17, :] - state[..., 5, :])
        longitudinal = _unit(state[..., 9, :] - state[..., 0, :])
        z = _unit(np.cross(lateral, longitudinal))
        y = _unit(root_rays - np.sum(root_rays*z[..., None, :], axis=-1,
                                    keepdims=True)*z[..., None, :])
        z = np.broadcast_to(z[..., None, :], y.shape)
        x = _unit(np.cross(y, z))
        frames = np.stack((x, y, z), axis=-1)
    else:
        frames = np.asarray(frames, dtype=np.float64)
        frames = np.broadcast_to(frames, (*state.shape[:-2], 5, 3, 3)).copy()
        if (not np.isfinite(frames).all()
                or not np.allclose(np.swapaxes(frames, -1, -2) @ frames,
                                   np.eye(3), atol=1e-8, rtol=0)
                or not np.allclose(np.linalg.det(frames), 1, atol=1e-8, rtol=0)):
            raise ValueError('frames must be proper orthonormal matrices')
    cal = dict(version=VERSION, state=state.copy(), wrist=state[..., 0, :].copy(),
               roots=state[..., ROOTS, :].copy(), lengths=lengths,
               frames=frames)
    angles, diagnostics = _encode_directions(cal, directions)
    cal['state_angles'] = angles
    cal['state_diagnostics'] = diagnostics
    return cal


def _encode_directions(cal, directions):
    # Row-vector world-to-local: frames hold local axes as world columns.
    u = directions @ cal['frames']
    first = u[..., 0, :]
    horizontal = np.linalg.norm(first[..., :2], axis=-1)
    singular = horizontal < 1e-8
    alpha = np.arctan2(-first[..., 0], first[..., 1])
    # At the pole abduction is unobservable: explicit deterministic fallback.
    alpha = np.where(horizontal == 0, 0., alpha)
    theta1 = np.arctan2(first[..., 2], horizontal)
    n = np.stack((np.cos(alpha), np.sin(alpha), np.zeros_like(alpha)), axis=-1)
    cross = np.cross(u[..., :-1, :], u[..., 1:, :])
    cross_norm = np.linalg.norm(cross, axis=-1)
    oriented = np.sum(cross*n[..., None, :], axis=-1)
    magnitude = _bend(u)
    # Preserve TRUE 3D bend magnitude, not the angle after planar projection.
    # Exactly ambiguous sign chooses +; all such cases remain visible in flags.
    sign = np.where(oriented < 0, -1., 1.)
    flexion = sign * magnitude
    ambiguous = ((magnitude > 1e-8)
                 & ((np.abs(oriented) <= 1e-3*cross_norm) | (cross_norm < 1e-10)))
    angles = np.concatenate((alpha[..., None], theta1[..., None], flexion), axis=-1)
    diagnostics = dict(
        abduction_unobservable=singular,
        abduction_ill_conditioned=horizontal < 1e-3,
        flexion_sign_ambiguous=ambiguous,
        out_of_plane_rad=np.arcsin(np.clip(np.abs(np.sum(u*n[..., None, :], axis=-1)), 0, 1)),
        absolute_angle_branch_near_pi=np.abs(alpha) > np.pi - .01,
    )
    return angles.reshape(*angles.shape[:-2], 20), diagnostics


def encode_absolute(cal, points):
    """Return absolute 20D and diagnostics, in the SAME wrist frame as state.

    alpha in [-pi,pi], theta1 in [-pi/2,pi/2], theta2/3 in [-pi,pi].
    Singular/branch/sign flags are diagnostics, not automatic discard decisions.
    Zero bones and nonfinite values raise ValueError; no invalid labels emitted.
    """
    points = _points(points)
    angles, diagnostics = _encode_directions(cal, _unit(_bones(points)))
    return dict(angles=angles, diagnostics=diagnostics)


def decode_absolute(cal, angles):
    """FK: u_i = Rz(alpha) Rx(sum(theta[:i+1])) e_y; no angle clipping."""
    angles = np.asarray(angles, dtype=np.float64)
    if angles.shape[-1:] != (20,) or not np.isfinite(angles).all():
        raise ValueError('Expected finite (...,20) angles in radians')
    a = angles.reshape(*angles.shape[:-1], 5, 4)
    alpha, beta = a[..., 0, None], np.cumsum(a[..., 1:], axis=-1)
    u = np.stack((-np.sin(alpha)*np.cos(beta),
                  np.cos(alpha)*np.cos(beta), np.sin(beta)), axis=-1)
    world = u @ np.swapaxes(cal['frames'], -1, -2)
    moving = cal['roots'][..., None, :] + np.cumsum(world*cal['lengths'][..., None], axis=-2)
    roots = np.broadcast_to(cal['roots'], (*moving.shape[:-2], 3))
    chain = np.concatenate((roots[..., None, :], moving), axis=-2)
    points = np.empty((*chain.shape[:-3], 21, 3), dtype=chain.dtype)
    points[..., 0, :] = cal['wrist']
    points[..., 1:, :] = chain.reshape(*chain.shape[:-3], 20, 3)
    return points


def encode_delta(state, points, frames=None):
    """Return delta, absolute angles, calibration and input diagnostics.

    Delta is literal target_absolute-state_absolute, with no wrapping/smoothing.
    For nonplanar state, zero delta decodes to a planarized state, NOT the exact
    original points. This loss is intentional and must be measured separately.
    """
    cal = calibrate(state, frames)
    result = encode_absolute(cal, points)
    return dict(delta=result['angles']-cal['state_angles'], angles=result['angles'],
                state_angles=cal['state_angles'], calibration=cal,
                diagnostics=result['diagnostics'])


def decode_delta(state, delta, frames=None):
    cal = calibrate(state, frames)
    return decode_absolute(cal, cal['state_angles'] + np.asarray(delta))


def decode_torch(cal, angles, relative=False):
    """Differentiable FK for torch angles (...,20); cal is constant NumPy state.

    Use the same broadcasting rules as NumPy. No hard limits and no gradient
    through calibration; wrist/roots are fixed so carry no angle gradient.
    """
    import torch
    if angles.shape[-1:] != (20,) or not angles.is_floating_point():
        raise ValueError('Expected floating torch angles (...,20)')
    def tensor(name):
        return torch.as_tensor(np.array(cal[name], copy=True), device=angles.device, dtype=angles.dtype)
    if relative:
        angles = angles + tensor('state_angles')
    a = angles.reshape(*angles.shape[:-1], 5, 4)
    alpha, beta = a[..., 0, None], a[..., 1:].cumsum(-1)
    u = torch.stack((-alpha.sin()*beta.cos(), alpha.cos()*beta.cos(), beta.sin()), -1)
    world = u @ tensor('frames').transpose(-1, -2)
    moving = tensor('roots')[..., None, :] + (world*tensor('lengths')[..., None]).cumsum(-2)
    roots = tensor('roots').expand(*moving.shape[:-2], 3)
    chain = torch.cat((roots[..., None, :], moving), -2)
    wrist = tensor('wrist').expand(*chain.shape[:-3], 3)
    return torch.cat((wrist[..., None, :], chain.reshape(*chain.shape[:-3], 20, 3)), -2)


def reconstruction_metrics(cal, original, reconstructed):
    """Errors in radians and INPUT length units; positions never imply failure.

    root_bend is the old wrist->root->first-joint angle: NOT this model's MCP.
    """
    original, reconstructed = _points(original), _points(reconstructed)
    u, v = _unit(_bones(original)), _unit(_bones(reconstructed))
    before, _ = _encode_directions(cal, u)
    after, _ = _encode_directions(cal, v)
    difference = (before-after).reshape(*before.shape[:-1], 5, 4)
    distance = np.linalg.norm(original-reconstructed, axis=-1)
    def root_bend(p, d):
        ray = _unit(p[..., ROOTS, :] - p[..., 0:1, :])
        first = d[..., 0, :]
        return np.arctan2(np.linalg.norm(np.cross(ray, first), axis=-1), np.sum(ray*first, axis=-1))
    return dict(
        mcp_flexion_error_rad=np.abs(difference[..., 1]),
        abduction_periodic_error_rad=np.abs(np.arctan2(np.sin(difference[..., 0]), np.cos(difference[..., 0]))),
        pip_dip_error_rad=np.abs(_bend(u)-_bend(v)),
        first_direction_error_rad=np.arctan2(np.linalg.norm(np.cross(u[..., 0, :], v[..., 0, :]), axis=-1), np.sum(u[..., 0, :]*v[..., 0, :], axis=-1)),
        root_bend_error_rad=np.abs(root_bend(original, u)-root_bend(reconstructed, v)),
        fixed_bone_error=np.abs(np.linalg.norm(_bones(reconstructed), axis=-1)-cal['lengths']),
        source_bone_relative_change=np.abs(np.linalg.norm(_bones(original), axis=-1)/cal['lengths']-1),
        point_error=distance,
        tip_error=distance[..., TIPS],
    )


def align_wrist(state, points):
    """Optional rigid palm alignment; wrist motion is SEPARATE from the 20D.

    Fits roots [5,9,13,17] by proper rotation about the wrist. This is an
    observation-derived pose, not measured wrist orientation. Returns aligned
    points, pose, and root residual (same units). Degenerate pose raises.
    """
    state, points = np.broadcast_arrays(_points(state), _points(points))
    sw, tw = state[..., 0:1, :], points[..., 0:1, :]
    x, y = state-sw, points-tw
    roots = [5, 9, 13, 17]
    u, singular, vt = np.linalg.svd(np.swapaxes(x[..., roots, :], -1, -2) @ y[..., roots, :])
    if np.any(singular[..., 1] <= np.maximum(singular[..., 0]*1e-8, 1e-30)):
        raise ValueError('Degenerate palm: wrist rotation cannot be estimated')
    sign = np.ones_like(singular)
    sign[..., -1] = np.linalg.det(u @ vt)
    rotation = (u*sign[..., None, :]) @ vt
    aligned = y @ np.swapaxes(rotation, -1, -2) + sw
    pose = dict(state_wrist=sw, target_wrist=tw, row_rotation=rotation)
    residual = np.linalg.norm(aligned[..., roots, :]-state[..., roots, :], axis=-1)
    return aligned, pose, residual


def restore_wrist(points, pose):
    return (np.asarray(points)-pose['state_wrist']) @ pose['row_rotation'] + pose['target_wrist']
