"""Lossy Ego labels: fixed MCP plane, projected distal directions, state bones.

Same FK/20D layout as planar20. Reference frames, roots and lengths use state
only. MCP defines the allowed plane; distal annotation noise cannot rotate it.
No URDF, anatomical angle limits, collision or temporal smoothing is implied.
"""
import numpy as np
try:
    from . import planar20 as base
except ImportError:
    import planar20 as base

VERSION = 'ego_state20_mcp_plane_projection_v3'
SEQUENCE_VERSION = 'ego_state20_isolated_spike_then_mcp_projection_v4'
ROOTS, TIPS, FINGERS = base.ROOTS, base.TIPS, base.FINGERS
ANGLE_NAMES = base.ANGLE_NAMES
decode_absolute = base.decode_absolute
decode_torch = base.decode_torch
align_wrist = base.align_wrist
restore_wrist = base.restore_wrist


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def _directions(q):
    alpha = q[..., 0, None]
    beta = np.cumsum(q[..., 1:], axis=-1)
    return np.stack((-np.sin(alpha)*np.cos(beta),
                     np.cos(alpha)*np.cos(beta), np.sin(beta)), axis=-1)


def encode_absolute(cal, points, *, near_deg=None, full_deg=None):
    """Encode wrist-aligned points with a lossy MCP-plane projection.

    alpha/theta1 come from the observed proximal bone in state-fixed frames.
    n=(cos(alpha),sin(alpha),0) is the MCP-plane normal. Each distal unit vector
    u is replaced by normalize(u - (u dot n)*n); this is the nearest in-plane
    unit direction. Original target bone lengths never enter the encoder.

    Max bone deviation <= near_deg (default 3): preserve original angle labels.
    >= full_deg (default 10): use the projected directions. Between thresholds,
    smoothstep blends cumulative bone headings along their shortest arcs.
    Thus near-planar angle fidelity has priority over Cartesian reconstruction.

    Arbitrary four-point coplanarity is insufficient: the plane must match MCP.
    SVD planarity is diagnostic only. Pure-normal projections have no observable
    in-plane direction; retain the old heading and flag them. The MCP plane at
    a proximal pole is also unobservable and explicitly flagged by the base API.
    """
    options = cal.get('encoder_options', {})
    near_deg = options.get('near_deg', 3.) if near_deg is None else near_deg
    full_deg = options.get('full_deg', 10.) if full_deg is None else full_deg
    if not (np.isfinite(near_deg) and np.isfinite(full_deg) and 0 <= near_deg < full_deg < 90):
        raise ValueError('Require 0 <= near_deg < full_deg < 90')
    points = base._points(points)
    directions = base._unit(base._bones(points))
    u = directions @ cal['frames']
    raw_q, legacy_diag = base._encode_directions(cal, directions)
    q0 = raw_q.reshape(*raw_q.shape[:-1], 5, 4)
    alpha = q0[..., 0]
    y = np.stack((-np.sin(alpha), np.cos(alpha), np.zeros_like(alpha)), axis=-1)
    along = np.sum(u*y[..., None, :], axis=-1)
    projection_norm = np.hypot(along, u[..., 2])
    unobservable = projection_norm < 1e-8
    old_beta = np.cumsum(q0[..., 1:], axis=-1)
    beta = np.arctan2(u[..., 2], along)
    beta = np.where(unobservable, old_beta, beta)
    beta[..., 0] = old_beta[..., 0]  # MCP angles remain exactly unchanged.
    deviation = np.max(legacy_diag['out_of_plane_rad'], axis=-1)
    x = np.clip((np.rad2deg(deviation)-near_deg)/(full_deg-near_deg), 0, 1)
    weight = x*x*(3-2*x)
    blended = old_beta + weight[..., None]*_wrap(beta-old_beta)
    q = q0.copy()
    q[..., 2:] = np.where((weight > 0)[..., None], _wrap(np.diff(blended, axis=-1)), q0[..., 2:])
    out = _directions(q)
    old = _directions(q0)
    # Geometric check independent of observed lengths: joint-direction loss.
    direction_before = np.sum((old-u)**2, axis=(-1, -2))
    direction_after = np.sum((out-u)**2, axis=(-1, -2))
    _, singular, vt = np.linalg.svd(u)
    intrinsic = np.arcsin(np.clip(np.abs(np.sum(u*vt[..., -1:, :], axis=-1)), 0, 1)).max(axis=-1)
    lengths = cal['lengths']/cal['lengths'].sum(axis=-1, keepdims=True)
    shape_error = lambda v: np.sum(np.cumsum((v-u)*lengths[..., None], axis=-2)**2, axis=(-1,-2))
    diagnostics = dict(legacy_diag)
    diagnostics.update(
        intrinsic_nonplanarity_rad=intrinsic,
        mcp_plane_deviation_rad=deviation,
        near_planar=(x == 0),
        fit_weight=weight,
        plane_ill_conditioned=(singular[..., 1] < 1e-3),
        projection_unobservable=unobservable,
        normalized_shape_loss_before=shape_error(old),
        normalized_shape_loss_after=shape_error(out),
        direction_loss_before=direction_before,
        direction_loss_after=direction_after,
        angle_adjustment_rad=_wrap(q-q0),
        model_plane_residual_rad=deviation,
    )
    return dict(angles=q.reshape(*q.shape[:-2], 20), diagnostics=diagnostics)


def calibrate(state, frames=None, **options):
    cal = base.calibrate(state, frames)
    cal['version'] = VERSION
    cal['encoder_options'] = dict(options)
    result = encode_absolute(cal, state, **options)
    cal['state_angles'] = result['angles']
    cal['state_diagnostics'] = result['diagnostics']
    return cal


def encode_delta(state, points, frames=None, **options):
    cal = calibrate(state, frames, **options)
    result = encode_absolute(cal, points, **options)
    return dict(delta=result['angles']-cal['state_angles'], angles=result['angles'],
                state_angles=cal['state_angles'], calibration=cal,
                diagnostics=result['diagnostics'])


def decode_delta(state, delta, frames=None, **options):
    cal = calibrate(state, frames, **options)
    return decode_absolute(cal, cal['state_angles']+np.asarray(delta))


def diagnose_sequence(aligned_points, *, time_axis=0, spike_deg=20., neighbor_deg=10.):
    """Flag isolated direction spikes in EACH of the three bones; never repair.

    Input must already be aligned to the state wrist. A middle frame is a
    candidate only when both neighbors agree within neighbor_deg and its
    direction differs from their spherical midpoint by more than spike_deg.
    Endpoints have no two-sided evidence and are never flagged. This is an
    annotation-quality heuristic, not proof of an invalid anatomical pose.
    Returned arrays insert (5 fingers,3 bones) after the input leading axes.
    """
    if not (0 < neighbor_deg < spike_deg < 90):
        raise ValueError('Require 0 < neighbor_deg < spike_deg < 90')
    points = base._points(aligned_points)
    leading_ndim = points.ndim-2
    if leading_ndim < 1 or not -leading_ndim <= time_axis < leading_ndim:
        raise ValueError('time_axis must select a leading point dimension')
    axis = time_axis % leading_ndim
    u = np.moveaxis(base._unit(base._bones(points)), axis, 0)
    mask = np.zeros(u.shape[:-1], dtype=bool)
    deviation = np.zeros(u.shape[:-1], dtype=float)
    neighbor_angle = np.zeros_like(deviation)
    if len(u) >= 3:
        previous, following = u[:-2], u[2:]
        agreement = np.arccos(np.clip(np.sum(previous*following, axis=-1), -1, 1))
        midpoint = previous+following
        midpoint /= np.maximum(np.linalg.norm(midpoint, axis=-1, keepdims=True), 1e-12)
        residual = np.arccos(np.clip(np.sum(u[1:-1]*midpoint, axis=-1), -1, 1))
        deviation[1:-1] = residual
        neighbor_angle[1:-1] = agreement
        mask[1:-1] = (agreement <= np.deg2rad(neighbor_deg)) & (residual > np.deg2rad(spike_deg))
    return dict(isolated_direction_spike=np.moveaxis(mask, 0, axis),
                midpoint_deviation_rad=np.moveaxis(deviation, 0, axis),
                neighbor_disagreement_rad=np.moveaxis(neighbor_angle, 0, axis),
                endpoints_checked=False, modifies_labels=False)


def repair_isolated_spikes(aligned_points, *, time_axis=0,
                           spike_deg=20., neighbor_deg=10.):
    """Repair only isolated per-bone direction spikes using original neighbors.

    Input: consecutive, equally spaced frames in the STATE wrist frame.
    Each bone uses the diagnostic's 20/10-degree gate. Adjacent candidate flags
    on the SAME bone are both rejected: alternating/multi-frame corruption is
    ambiguous. All decisions and replacements use the untouched input once;
    there is no iterative smoothing, cross-chunk lookup or endpoint repair.

    Replace a flagged unit direction by normalize(u[t-1]+u[t+1]), keeping the
    input segment lengths and roots in this intermediate point set. Rebuilding
    a proximal bone necessarily moves downstream points, but their unflagged
    segment directions are retained. Final FK separately enforces state bones.
    Affected fingers are rebuilt; untouched fingers/frames remain bit-identical.
    """
    points = base._points(aligned_points)
    diagnostics = diagnose_sequence(points, time_axis=time_axis,
                                    spike_deg=spike_deg, neighbor_deg=neighbor_deg)
    axis = time_axis % (points.ndim-2)
    source = np.moveaxis(points, axis, 0)
    bones = base._bones(source)
    lengths = np.linalg.norm(bones, axis=-1)
    unit = bones/lengths[..., None]
    candidate = np.moveaxis(diagnostics['isolated_direction_spike'], axis, 0)
    adjacent = np.zeros_like(candidate)
    adjacent[1:] |= candidate[:-1]
    adjacent[:-1] |= candidate[1:]
    repair = candidate & ~adjacent
    changed = unit.copy()
    if len(unit) >= 3:
        midpoint = unit[:-2]+unit[2:]
        midpoint /= np.maximum(np.linalg.norm(midpoint, axis=-1, keepdims=True), 1e-12)
        changed[1:-1] = np.where(repair[1:-1, ..., None], midpoint, unit[1:-1])
    # Preserve unaffected coordinates exactly, including roots and wrist.
    roots = source[..., ROOTS, :]
    rebuilt = roots[..., None, :] + np.cumsum(changed*lengths[..., None], axis=-2)
    chain = source[..., 1:, :].reshape(*source.shape[:-2], 5, 4, 3).copy()
    chain[..., 1:, :] = np.where(repair.any(axis=-1)[..., None, None], rebuilt, chain[..., 1:, :])
    corrected = source.copy()
    corrected[..., 1:, :] = chain.reshape(*source.shape[:-2], 20, 3)
    adjustment = np.where(repair, np.arctan2(np.linalg.norm(np.cross(unit, changed), axis=-1),
                                           np.sum(unit*changed, axis=-1)), 0.)
    diagnostics = dict(diagnostics,
        repaired_bone_mask=np.moveaxis(repair, 0, axis),
        rejected_adjacent_candidate=np.moveaxis(candidate & adjacent, 0, axis),
        direction_adjustment_rad=np.moveaxis(adjustment, 0, axis),
        modifies_labels=True, spike_deg=float(spike_deg), neighbor_deg=float(neighbor_deg),
        uses_future_frame=True, sampling='consecutive equally spaced frames')
    return dict(points=np.moveaxis(corrected, 0, axis), diagnostics=diagnostics)


def encode_sequence(cal, aligned_points, *, time_axis=0,
                    spike_deg=20., neighbor_deg=10., **spatial_options):
    """Offline chunk encoder: isolated-spike repair -> MCP-plane 20D.

    `cal` still comes ONLY from original state. Original/repaired observations
    and all repair masks are returned separately. Needs one future frame for
    interior decisions; this is not a causal real-time filtering API.
    """
    original = base._points(aligned_points)
    repaired = repair_isolated_spikes(original, time_axis=time_axis,
                                      spike_deg=spike_deg, neighbor_deg=neighbor_deg)
    encoded = encode_absolute(cal, repaired['points'], **spatial_options)
    return dict(version=SEQUENCE_VERSION, angles=encoded['angles'],
                delta=encoded['angles']-cal['state_angles'],
                original_points=original.copy(), repaired_points=repaired['points'],
                diagnostics=encoded['diagnostics'], temporal_diagnostics=repaired['diagnostics'])
