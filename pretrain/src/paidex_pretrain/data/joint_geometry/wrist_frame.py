"""Optional wrist-pose separation. This pose is NOT part of the hand's 20D.

Arrays use row-vector XYZ coordinates, consistent length units, and broadcasting
over leading dimensions. For [B,T,H,21,3] targets pass state[:,None].
Only NumPy is required. Pose estimation uses the four non-thumb root points;
it is an observation-based best rigid alignment, not measured wrist orientation.
"""
import numpy as np

ROOTS = np.array([5, 9, 13, 17])

def to_state_wrist_frame(state, points):
    """Return (aligned_points, transform, diagnostics).

    aligned_points have the state wrist origin and wrist orientation. Transform
    holds row_rotation (state→target), target_wrist and state_wrist. Root/palm
    deformation is retained in aligned_points; this routine does not fit fingers.
    """
    state, points = np.asarray(state, dtype=np.float64), np.asarray(points, dtype=np.float64)
    if state.shape[-2:] != (21, 3) or points.shape[-2:] != (21, 3):
        raise ValueError('state and points must end in (21, 3)')
    state, points = np.broadcast_arrays(state, points)
    if not np.isfinite(state).all() or not np.isfinite(points).all():
        raise ValueError('Nonfinite keypoints')
    sw, tw = state[..., 0:1, :], points[..., 0:1, :]
    x, y = state-sw, points-tw
    h = np.swapaxes(x[..., ROOTS, :], -1, -2) @ y[..., ROOTS, :]
    u, singular, vt = np.linalg.svd(h)
    sign = np.ones_like(singular)
    sign[..., -1] = np.linalg.det(u @ vt)
    rotation = (u * sign[..., None, :]) @ vt
    aligned = y @ np.swapaxes(rotation, -1, -2) + sw
    transform = {'row_rotation': rotation, 'state_wrist': sw, 'target_wrist': tw}
    diagnostics = {
        'palm_pose_degenerate': singular[..., 1] <= np.maximum(singular[..., 0]*1e-8, 1e-30),
        'palm_alignment_rms': np.sqrt(np.mean(np.sum((aligned[..., ROOTS, :]-state[..., ROOTS, :])**2, axis=-1), axis=-1)),
    }
    return aligned, transform, diagnostics

def from_state_wrist_frame(points, transform):
    """Restore separate target wrist pose; no angle or length fitting occurs."""
    points = np.asarray(points, dtype=np.float64)
    return (points-transform['state_wrist']) @ transform['row_rotation'] + transform['target_wrist']
