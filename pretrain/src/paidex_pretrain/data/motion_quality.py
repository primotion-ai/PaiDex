"""Metric motion diagnostics; no smoothing or modification of action targets."""
import numpy as np

BONES = np.array([(0,1),(1,2),(2,3),(3,4)] +
                 [(a,b) for s in (5,9,13,17) for a,b in ((0,s),(s,s+1),(s+1,s+2),(s+2,s+3))])


def motion_metrics(xyz, source, times):
    xyz = np.asarray(xyz, dtype=np.float64)
    source, times = np.asarray(source), np.asarray(times)
    dt = np.diff(times)
    edge_valid = (np.diff(source) == 1) & (dt > 0)
    triple_valid = edge_valid[:-1] & edge_valid[1:]
    wrists = xyz[:, :, 0]
    relative = xyz - wrists[:, :, None]
    velocities = np.diff(wrists, axis=0)/np.maximum(dt[:,None,None], 1e-8)
    shape_velocities = np.diff(relative, axis=0)/np.maximum(dt[:,None,None,None], 1e-8)
    midpoint_dt = np.maximum((dt[:-1]+dt[1:])/2, 1e-8)
    acceleration = np.diff(velocities, axis=0)/midpoint_dt[:,None,None]
    shape_acceleration = np.diff(shape_velocities, axis=0)/midpoint_dt[:,None,None,None]
    y = relative[:, :, 9]
    palm_length = np.linalg.norm(y, axis=-1)
    y = y/np.maximum(palm_length[:,:,None], 1e-12)
    xraw = xyz[:,:,5]-xyz[:,:,17]
    palm_width = np.linalg.norm(xraw, axis=-1)
    x = xraw-np.sum(xraw*y, axis=-1, keepdims=True)*y
    xnorm = np.linalg.norm(x, axis=-1)
    conditioning = xnorm/np.maximum(palm_width, 1e-12)
    x = x/np.maximum(xnorm[:,:,None], 1e-12)
    rotation = np.stack([x,y,np.cross(x,y)],axis=-1)
    trace = np.sum(rotation[:-1]*rotation[1:], axis=(-2,-1))
    angular_speed = np.arccos(np.clip((trace-1)/2,-1,1))/np.maximum(dt[:,None],1e-8)
    lengths = np.linalg.norm(xyz[:,:,BONES[:,0]]-xyz[:,:,BONES[:,1]],axis=-1)
    bone_change = np.abs(np.log(np.maximum(lengths[1:],1e-8)/np.maximum(lengths[:-1],1e-8)))
    return dict(edge_valid=edge_valid,triple_valid=triple_valid,
                wrist_speed=np.linalg.norm(velocities,axis=-1).max(1),
                relative_joint_speed=np.linalg.norm(shape_velocities,axis=-1).max((1,2)),
                wrist_acceleration=np.linalg.norm(acceleration,axis=-1).max(1),
                relative_joint_acceleration=np.linalg.norm(shape_acceleration,axis=-1).max((1,2)),
                angular_speed=angular_speed.max(1),bone_change=bone_change.max((1,2)),
                bone_lengths=lengths,palm_length=palm_length,palm_width=palm_width,
                frame_conditioning=conditioning.min(1),
                inter_wrist_distance=np.linalg.norm(wrists[:,1]-wrists[:,0],axis=-1),
                hand_radius=np.linalg.norm(relative,axis=-1).max((1,2)))


def span_hits(source, mask, low, high, kind):
    """Reject only anomalies whose complete supporting span is in the window.

    Frames use [low,high], edges [low,high), triple centers (low,high).
    Consequently a jump from the final action frame to the next frame never
    invalidates an otherwise clean action window.
    """
    points = np.asarray(source)[np.asarray(mask)]
    left = np.searchsorted(points, low, side='right' if kind == 'triple' else 'left')
    right = np.searchsorted(points, high, side='right' if kind == 'frame' else 'left')
    return right > left


def strict_window_flags(xyz,source,times,head,observation_times,anchors,targets,low,high,policy):
    m = motion_metrics(xyz,source,times)
    flags = {}
    for metric in ('wrist_speed','relative_joint_speed','angular_speed','bone_change'):
        bad = m['edge_valid'] & ((m[metric] > policy[metric]) | ~np.isfinite(m[metric]))
        flags[metric] = span_hits(source[:-1],bad,low,high,'edge')
    for metric in ('wrist_acceleration','relative_joint_acceleration'):
        bad = m['triple_valid'] & ((m[metric] > policy[metric]) | ~np.isfinite(m[metric]))
        flags[metric] = span_hits(source[1:-1],bad,low,high,'triple')
    lengths = m['bone_lengths']
    reference = np.nanmedian(np.where(lengths > 1e-5,lengths,np.nan),axis=0)
    reference = np.maximum(reference,1e-5)
    bad_geometry = ((lengths > policy['maximum_bone_length_m']) |
                    (lengths > reference[None]*policy['bone_reference_multiplier']) |
                    (lengths < reference[None]/policy['bone_reference_multiplier'])).any((1,2))
    bad_geometry |= (m['palm_length'].min(1)<policy['minimum_palm_length_m'])
    bad_geometry |= (m['palm_width'].min(1)<policy['minimum_palm_width_m'])
    bad_geometry |= (m['hand_radius']>policy['maximum_hand_radius_m'])
    bad_geometry |= (m['inter_wrist_distance']>policy['maximum_inter_wrist_distance_m'])
    bad_geometry |= ~np.isfinite(xyz).all((1,2,3))
    flags['joint_geometry'] = span_hits(source,bad_geometry,low,high,'frame')
    flags['unstable_wrist_frame'] = span_hits(source,m['frame_conditioning']<policy['minimum_frame_conditioning'],low,high,'frame')
    displacement = np.linalg.norm(xyz[targets]-xyz[anchors,None],axis=-1).max((1,2,3))
    flags['excessive_window_displacement'] = (displacement > policy['maximum_window_displacement_m']) | ~np.isfinite(displacement)
    head = np.asarray(head)
    flags['invalid_head_state'] = (~np.isfinite(head).all(1)) | (np.abs(np.linalg.norm(head[:,3:],axis=1)-1)>.01)
    flags['extreme_head_world_position'] = np.linalg.norm(head[:,:3],axis=1)>policy['maximum_head_position_m']
    if policy['head_speed'] is None:
        return flags,m,displacement
    hdt = np.diff(observation_times)
    hs = np.linalg.norm(np.diff(head[:,:3],axis=0),axis=1)/np.maximum(hdt,1e-8)
    bad_head = (hdt>0) & ((hs>policy['head_speed']) | ~np.isfinite(hs))
    flags['head_motion'] = np.zeros(len(anchors),dtype=bool)
    # Use two observed poses only when their complete interval is inside the
    # current 4/32-frame context; do not consult a later observation as a gate.
    start_times = times[np.searchsorted(source,low)]
    end_times = times[np.searchsorted(source,high)]
    for h in np.flatnonzero(bad_head):
        flags['head_motion'] |= (start_times<=observation_times[h]) & (end_times>=observation_times[h+1])
    return flags,m,displacement
