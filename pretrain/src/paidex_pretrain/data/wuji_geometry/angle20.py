"""Angle-first Ego encoding: fixed state geometry, local observed joint angles.

A preserves four-finger adjacent-bone bend magnitudes, signed by the Wuji hinge
plane. B locally projects off-plane observations, then applies palmar policy;
sequence B additionally fixes isolated unit-direction spikes on the state-length
skeleton. No whole-chain direction / keypoint objective or IK optimization.

Thumb uses its separate relative URDF axes. Its local hinge angles are inferred
in observation-transported parent frames; geometric inter-bone angles are NOT
identical to its URDF joint coordinates. Unobservable components are flagged.
"""
import numpy as np
from . import chain20 as k
from . import planar20 as p
from .ego20 import repair_isolated_spikes

VERSION='wuji_state_anglefirst_v2'
ROOTS,TIPS,FINGERS,ANGLE_NAMES=k.ROOTS,k.TIPS,k.FINGERS,k.ANGLE_NAMES
wrap=k.wrap
align_wrist,restore_wrist=k.align_wrist,k.restore_wrist
decode_absolute,decode_torch=k.decode_absolute,k.decode_torch
palmar_penalty_torch=k.palmar_penalty_torch


def calibrate(state,sides):
    cal=k.calibrate_geometry(state,sides);cal['version']=VERSION
    for variant in ['A','B']:
        cal[f'state_angles_{variant}']=encode_absolute(cal,state,variant=variant)['angles']
    return cal


def state_length_points(cal,points):
    """Replace root positions and all visible lengths; retain EVERY unit direction."""
    u=p._unit(p._bones(p._points(points)))
    moving=cal['roots'][...,None,:]+np.cumsum(u*cal['lengths'][...,None],axis=-2)
    roots=np.broadcast_to(cal['roots'][...,None,:],(*moving.shape[:-2],1,3))
    chains=np.concatenate((roots,moving),axis=-2)
    result=np.empty((*chains.shape[:-3],21,3));result[...,0,:]=cal['wrist']
    result[...,1:,:]=chains.reshape(*chains.shape[:-3],20,3)
    return result


def _transport(source,target):
    """Minimal rotation carrying one unit direction to another; flag antipodes."""
    cross=np.cross(source,target);dot=np.clip(np.sum(source*target,axis=-1),-1,1)
    x,y,z=np.moveaxis(cross,-1,0);zero=np.zeros_like(x)
    skew=np.stack((zero,-z,y,z,zero,-x,-y,x,zero),axis=-1).reshape(*dot.shape,3,3)
    R=np.eye(3)+skew+(skew@skew)/np.maximum(1+dot,1e-10)[...,None,None]
    antipodal=dot< -1+1e-8
    # Deterministic half-turn about a perpendicular vector; twist is ambiguous.
    reference=np.eye(3)[np.argmin(np.abs(source),axis=-1)]
    axis=p._unit(np.cross(source,reference))
    halfturn=2*axis[..., :,None]*axis[...,None,:]-np.eye(3)
    return np.where(antipodal[...,None,None],halfturn,R),antipodal


def _observed_local_angles(cal,u):
    """Local inverse. Root uses only bone 0; each hinge uses its local neighbors."""
    fixed=cal['relative'][...,1,:,:]
    sx=cal['axes'][...,0,0]
    # u0_x = -(R02[0,0]*sin(b) + R02[0,2]*cos(b)); root Rx leaves X fixed.
    c0,c2=fixed[...,0,0],fixed[...,0,2]
    amplitude=np.hypot(c0,c2);phi=np.arctan2(c2,c0)
    ratio=-u[...,0,0]/amplitude
    b=np.arcsin(np.clip(ratio,-1,1))-phi
    partial=fixed@k._rotation(cal['axes'][...,1,:],b)
    v=-partial[..., :,2]
    root_unobservable=(np.linalg.norm(u[...,0,1:],axis=-1)<1e-8)|(np.linalg.norm(v[...,1:],axis=-1)<1e-8)
    a=wrap(np.arctan2(u[...,0,1],-u[...,0,2])-np.arctan2(v[...,1],-v[...,2]))/sx
    a=np.where(root_unobservable,0.,a)
    R=k._rotation(cal['axes'][...,0,:],a)@partial
    q=np.zeros((*u.shape[:-2],4));q[...,0]=a;q[...,1]=b
    normal=(R@cal['axes'][...,2,:,None])[...,0]
    crosses=np.cross(u[...,:-1,:],u[...,1:,:]);crossnorm=np.linalg.norm(crosses,axis=-1)
    dot=np.sum(u[...,:-1,:]*u[...,1:,:],axis=-1)
    magnitude=np.arctan2(crossnorm,dot)
    oriented=np.sum(crosses*normal[...,None,:],axis=-1)
    sign=np.where(oriented< -1e-12,-1.,1.)
    q[...,2:]=sign*magnitude
    sign_ambiguous=(magnitude>1e-8)&(np.abs(oriented)<1e-8*np.maximum(crossnorm,1e-12))

    # Thumb: preserve the separate serial axes, transporting the parent frame
    # to the OBSERVED parent segment. A downstream measurement cannot change an
    # upstream q. No target-dependent bone lengths enter this calculation.
    thumb_R=R[...,0,:,:];thumb_u=u[...,0,:,:]
    thumb_unobservable=[];transport_ambiguous=[]
    for j in [2,3]:
        correction,ambiguous=_transport(-thumb_R[..., :,2],thumb_u[...,j-2,:])
        reference=correction@thumb_R@cal['relative'][...,0,j,:,:]
        local=(thumb_u[...,j-1,None,:]@reference)[...,0,:]
        norm=np.linalg.norm(local[...,1:],axis=-1)
        q[...,0,j]=np.where(norm<1e-8,0.,np.arctan2(local[...,1],-local[...,2])/cal['axes'][...,0,j,0])
        thumb_R=reference@k._rotation(cal['axes'][...,0,j,:],q[...,0,j])
        thumb_unobservable.append(norm<1e-8);transport_ambiguous.append(ambiguous)
    diag=dict(root_direction_unreachable=np.abs(ratio)>1+1e-10,
              root_twist_unobservable=root_unobservable,
              bend_sign_ambiguous=sign_ambiguous,
              thumb_hinge_unobservable=np.stack(thumb_unobservable,-1),
              thumb_transport_antipodal=np.stack(transport_ambiguous,-1))
    return q,R,diag


def _spatial_projection(cal,u,q,R,near_deg,full_deg):
    # Preserve MCP and PIP. A normal, tilted common plane is not an annotation
    # error merely because it differs from the transferred URDF hinge prior.
    model_normal=(R@cal['axes'][...,2,:,None])[...,0]
    cross=np.cross(u[...,0,:],u[...,1,:]);norm=np.linalg.norm(cross,axis=-1)
    weak=norm<np.sin(np.deg2rad(3.))
    measured=cross/np.maximum(norm,1e-12)[...,None]
    measured*=np.where(np.sum(measured*model_normal,axis=-1)<0,-1.,1.)[...,None]
    normal=np.where(weak[...,None],model_normal,measured)
    lateral=np.sum(u*normal[...,None,:],axis=-1)
    side_deviation=np.arcsin(np.clip(np.abs(lateral),0,1))
    distal=u[...,2,:]-lateral[...,2,None]*normal
    projected_norm=np.linalg.norm(distal,axis=-1)
    distal/=np.maximum(projected_norm,1e-12)[...,None]
    oriented=np.sum(np.cross(u[...,1,:],distal)*normal,axis=-1)
    projected=np.arctan2(oriented,np.sum(u[...,1,:]*distal,axis=-1))
    projected=np.where(np.abs(np.abs(projected)-np.pi)<1e-10,np.sign(q[...,3])*np.pi,projected)
    x=np.clip((np.rad2deg(side_deviation[...,2])-near_deg)/(full_deg-near_deg),0,1)
    weight=x*x*(3-2*x)
    invalid=projected_norm<1e-8
    weight=np.where(invalid,0.,weight);weight[...,0]=0
    out=q.copy();out[...,3]=np.where(weight>0,q[...,3]+weight*wrap(projected-q[...,3]),q[...,3])
    weights=np.stack((np.zeros_like(weight),weight),axis=-1)
    model_deviation=np.arcsin(np.clip(np.abs(np.sum(u*model_normal[...,None,:],axis=-1)),0,1))
    # A large disagreement already at the middle bone is ambiguous: it may be
    # an unmodelled palm/hinge orientation or a bad middle annotation. Report it;
    # do not change PIP to compensate for a later bone.
    middle_ambiguous=model_deviation[...,1]>np.deg2rad(full_deg)
    return out,dict(off_plane_rad=side_deviation,projection_weight=weights,
                    projection_unobservable=np.stack((np.zeros_like(invalid),invalid),-1),
                    proximal_plane_weak=weak,middle_plane_disagreement=middle_ambiguous)


def project_palmar(angles):
    q=np.asarray(angles,dtype=float)
    if q.shape[-1]!=20 or not np.isfinite(q).all():raise ValueError('finite (...,20) angles required')
    q=q.reshape(*q.shape[:-1],5,4).copy()
    for joint in [0,2,3]:q[...,1:,joint]=np.maximum(q[...,1:,joint],0.)
    return q.reshape(*q.shape[:-2],20)


def encode_absolute(cal,points,*,variant='A',near_deg=3.,full_deg=10.):
    if variant not in ['A','B']:raise ValueError('variant must be A/B')
    if not (0<=near_deg<full_deg<90):raise ValueError('Require 0 <= near < full < 90 degrees')
    u=p._unit(p._bones(p._points(points)))@cal['frames']
    observed,R,diag=_observed_local_angles(cal,u)
    projected,projection_diag=_spatial_projection(cal,u,observed,R,near_deg,full_deg)
    q=observed.copy() if variant=='A' else projected
    before_policy=q.copy()
    if variant=='B':q=project_palmar(q.reshape(*q.shape[:-2],20)).reshape(q.shape)
    diag.update(projection_diag)
    diag['spatial_adjustment_rad']=wrap(before_policy-observed)
    diag['palmar_adjustment_rad']=q-before_policy
    diag['angle_adjustment_rad']=wrap(q-observed)
    if variant=='A':diag['projection_weight']=np.zeros_like(diag['projection_weight'])
    shape=(*q.shape[:-2],20)
    return dict(version=f'{VERSION}_{variant}',angles=q.reshape(shape),
                observed_angles=observed.reshape(shape),diagnostics=diag)


def encode_sequence(cal,points,*,variant='B',time_axis=0,dt=None,near_deg=3.,full_deg=10.):
    original=p._points(points)
    if dt is not None:
        dt=np.asarray(dt,dtype=float)
        if not np.isfinite(dt).all() or np.any(dt<=0) or not np.allclose(dt,dt[...,:1],rtol=1e-5,atol=1e-9):
            raise ValueError('Consecutive equally spaced frames required')
    normalized=state_length_points(cal,original)
    if variant=='B':
        repair=repair_isolated_spikes(normalized,time_axis=time_axis)
        corrected=repair['points'];temporal=repair['diagnostics']
    elif variant=='A':corrected=normalized.copy();temporal=None
    else:raise ValueError('variant must be A/B')
    result=encode_absolute(cal,corrected,variant=variant,near_deg=near_deg,full_deg=full_deg)
    raw=encode_absolute(cal,original,variant='A')['angles']
    result['temporal_angle_adjustment_rad']=wrap(result['observed_angles']-raw)
    result.update(original_points=original.copy(),length_normalized_points=normalized,
                  temporal_points=corrected,original_angles=raw,
                  delta=result['angles']-cal[f'state_angles_{variant}'],
                  temporal_diagnostics=temporal)
    return result


def decode_delta(cal,delta,*,variant='A'):
    if variant not in ['A','B']:raise ValueError('variant must be A/B')
    return decode_absolute(cal,cal[f'state_angles_{variant}']+np.asarray(delta))
