"""First-state morphology + geometric 20D, NumPy float64, no IK or URDF.

Public API
----------
encode_delta(state, points, mode='signed', root_relative=True, strict=True) -> dict
    state: (...,21,3), points: (...,21,3), leading axes NumPy-broadcast.
    result['q']: (...,20), radians, five consecutive groups of
      [sphere_log_u, sphere_log_v, bend12_delta, bend23_delta].
    Also returns calibration and explicit diagnostics. Nonfinite or zero active
    bones raise in strict mode; strict=False returns NaN q and valid=False.
decode_delta(state, q, mode='signed', strict=True) -> points (...,21,3)
    Default encoding first transports all target finger directions from the
    observed wrist-to-root ray back to the corresponding state ray. This
    preserves all THREE interbone angles despite moving target roots.
    First-state wrist/root points and bone lengths are fixed. Zero q reproduces
    state. No wrist pose is encoded. Inputs must share a wrist coordinate frame;
    caller must remove changing wrist rotation before encoding. For chunks use
    encode_delta(state[:,None], future) with [B,T,H,21,3] future.

calibrate(state), encode_calibrated(cal, points), decode_calibrated(cal,q)
    avoid repeating calibration. Signed is default; unsigned is an explicit
    alternative. Calibration contains both axis conventions.

Signed bend = sign(cross(target bones) dot transported reference axis) times
unsigned 3-D angle. Reference axes are initial true cross axes, oriented toward
cross(proximal bone, palm normal), then transported by root swing and upstream
bend. A near-zero sign score is flagged: it is NOT a continuous anatomical
joint angle. The first two coordinates describe direction, not two physical
joint axes, and MUST NOT individually be wrapped modulo 2*pi.

Exact collinearity requires a declared palm-based fallback plane. Nonzero
crosses, however small, are NEVER replaced. Near-collinear condition is exposed.
At exactly antipodal first-bone directions a declared +basis-u log convention
is returned and direction_coordinate_valid=False. This is not a stable chart.
"""
from __future__ import annotations
import numpy as np

ROOTS=np.array([1,5,9,13,17]);MOVING=(ROOTS[:,None]+np.arange(1,4)).ravel()
EPS_LENGTH=1e-12
DEFAULT_PLANE_LOWCONF_SIN=np.sin(np.deg2rad(1.))
DEFAULT_SIGN_MARGIN=.05
DEFAULT_ANTIPODAL_MARGIN_RAD=np.deg2rad(1.)

def _unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x,dtype=float),where=n>0)

def _rot(v,n,t):
    c=np.cos(t)[...,None];s=np.sin(t)[...,None]
    return v*c+np.cross(n,v)*s+n*np.sum(n*v,axis=-1,keepdims=True)*(1-c)

def _angle(a,b):
    return np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1))

def _points(x,name):
    a=np.asarray(x,dtype=np.float64)
    if a.shape[-2:]!=(21,3):raise ValueError(f'{name} must end in (21,3), got {a.shape}')
    return a

def _q(x):
    a=np.asarray(x,dtype=np.float64)
    if a.shape[-1:]!=(20,):raise ValueError(f'q must end in (20,), got {a.shape}')
    return a

def _basis(u,palm,lateral):
    # e1 is projected palm normal: positive log-u moves toward that normal.
    first=palm-u*np.sum(palm*u,axis=-1,keepdims=True)
    second=lateral-u*np.sum(lateral*u,axis=-1,keepdims=True)
    use_second=np.linalg.norm(first,axis=-1)<=1e-12
    e1=np.where(use_second[...,None],second,first)
    # Only for already-invalid/fully degenerate hand frames; exposed below.
    bad=np.linalg.norm(e1,axis=-1)<=1e-12
    global_seed=np.eye(3)[np.argmin(np.abs(u),axis=-1)]
    third=global_seed-u*np.sum(global_seed*u,axis=-1,keepdims=True)
    e1=_unit(np.where(bad[...,None],third,e1));e2=_unit(np.cross(u,e1))
    return e1,e2,use_second,bad

def _oriented_axis(u,v,palm,lateral):
    raw=np.cross(u,v);norm=np.linalg.norm(raw,axis=-1);collinear=norm==0
    _,flex,_,bad=_basis(u,palm,lateral) # flex = u cross projected-palm direction.
    axis=_unit(raw);axis=np.where(collinear[...,None],flex,axis)
    alignment=np.sum(axis*flex,axis=-1)
    flip=np.where(alignment<0,-1.,1.)
    signed_axis=axis*flip[...,None]
    beta=_angle(u,v)
    # With an exact collinear pair, side is undefined; choose +pi (or zero).
    beta_signed=np.where(collinear,beta,flip*beta)
    return axis,signed_axis,beta,beta_signed,dict(cross_norm=norm,exact_collinear=collinear,low_confidence=norm<DEFAULT_PLANE_LOWCONF_SIN,condition=1/np.maximum(norm,np.finfo(float).tiny),reference_alignment=np.abs(alignment),reference_sign_ambiguous=np.abs(alignment)<DEFAULT_SIGN_MARGIN,fallback_invalid=bad)

def calibrate(state, *, strict=True):
    """Preserve full first-state geometry and both signed/unsigned axis choices."""
    state=_points(state,'state');finite=np.isfinite(state).all(axis=(-2,-1))
    safe=np.where(np.isfinite(state),state,0.)
    fingers=safe[...,1:,:].reshape(*safe.shape[:-2],5,4,3)
    bones=np.diff(fingers,axis=-2);lengths=np.linalg.norm(bones,axis=-1);u=_unit(bones)
    p=safe-safe[...,0:1,:]
    root_bones=p[...,ROOTS,:];root_lengths=np.linalg.norm(root_bones,axis=-1);root_directions=_unit(root_bones)
    lateral=_unit(p[...,17,:]-p[...,5,:]);longitudinal=_unit(p[...,9,:])
    palm_cross=np.cross(longitudinal,lateral);palm_norm=np.linalg.norm(palm_cross,axis=-1);palm=_unit(palm_cross)
    valid=finite&(lengths>EPS_LENGTH).all(axis=(-2,-1))&(root_lengths>EPS_LENGTH).all(axis=-1)&(palm_norm>1e-12)
    if strict and not np.all(valid):
        raise ValueError(f'Invalid first state: {int(np.size(valid)-np.count_nonzero(valid))} hands have nonfinite points, zero finger/root bones, or degenerate palm frame')
    pp=palm[...,None,:];ll=lateral[...,None,:]
    e1,e2,basis_fallback,basis_invalid=_basis(u[...,0,:],pp,ll)
    n12,n12s,b12,b12s,d12=_oriented_axis(u[...,0,:],u[...,1,:],pp,ll)
    n23,n23s,b23,b23s,d23=_oriented_axis(u[...,1,:],u[...,2,:],pp,ll)
    return dict(state=state.copy(),roots=safe[...,ROOTS,:].copy(),lengths=lengths,u=u,root_lengths=root_lengths,root_directions=root_directions,n12=n12s,n23=n23s,n12_signed=n12s,n23_signed=n23s,n12_unsigned=n12,n23_unsigned=n23,beta0_signed=np.stack([b12s,b23s],axis=-1),beta0_unsigned=np.stack([b12,b23],axis=-1),basis_u=e1,basis_v=e2,palm_normal=palm,palm_lateral=lateral,valid=valid,diagnostics=dict(finite_input=finite,zero_root_bone=(root_lengths<=EPS_LENGTH).any(axis=-1),zero_active_bone=(lengths<=EPS_LENGTH).any(axis=(-2,-1)),palm_degenerate=palm_norm<=1e-12,basis_palm_fallback=basis_fallback,basis_invalid=basis_invalid,state_plane_cross_norm=np.stack([d12['cross_norm'],d23['cross_norm']],axis=-1),state_plane_exact_collinear=np.stack([d12['exact_collinear'],d23['exact_collinear']],axis=-1),state_plane_low_confidence=np.stack([d12['low_confidence'],d23['low_confidence']],axis=-1),state_plane_condition=np.stack([d12['condition'],d23['condition']],axis=-1),state_axis_reference_alignment=np.stack([d12['reference_alignment'],d23['reference_alignment']],axis=-1),state_axis_sign_ambiguous=np.stack([d12['reference_sign_ambiguous'],d23['reference_sign_ambiguous']],axis=-1)))

def _mode(cal,mode):
    if mode not in ('signed','unsigned'):raise ValueError("mode must be 'signed' or 'unsigned'")
    return cal['n12_'+mode],cal['n23_'+mode],cal['beta0_'+mode]

def _swing_encode(cal,target_u1):
    u0=cal['u'][...,0,:]
    cross=np.cross(u0,target_u1);cn=np.linalg.norm(cross,axis=-1);dot=np.clip(np.sum(u0*target_u1,axis=-1),-1.,1.)
    theta=np.arctan2(cn,dot)
    tangent=target_u1-dot[...,None]*u0;tn=np.linalg.norm(tangent,axis=-1)
    exact_antipodal=(dot<0)&(cn<=8*np.finfo(float).eps)
    convention=exact_antipodal|(tn==0)
    direction=np.where(convention[...,None],cal['basis_u'],_unit(tangent))
    log=theta[...,None]*direction
    coords=np.stack([np.sum(log*cal['basis_u'],axis=-1),np.sum(log*cal['basis_v'],axis=-1)],axis=-1)
    # Reconstruct the exact same minimal swing used by decode, including declared
    # antipodal convention. No alternative hidden rotation is used for axis signs.
    n,t=_swing_decode(cal,coords)
    return coords,n,t,dict(direction_antipodal_singular=exact_antipodal,direction_near_antipodal=np.pi-theta<DEFAULT_ANTIPODAL_MARGIN_RAD,direction_antipodal_margin_rad=np.pi-theta,direction_coordinate_valid=~exact_antipodal)

def _swing_decode(cal,coords):
    tangent=coords[...,0,None]*cal['basis_u']+coords[...,1,None]*cal['basis_v']
    theta=np.linalg.norm(tangent,axis=-1)
    n=_unit(np.cross(cal['u'][...,0,:],tangent))
    n=np.where((theta==0)[...,None],cal['basis_v'],n)
    return n,theta


def _root_transport(cal,target_root_u):
    """Minimal state-root to target-root rotation; caller applies its inverse."""
    source=cal['root_directions'];cross=np.cross(source,target_root_u)
    cn=np.linalg.norm(cross,axis=-1);dot=np.clip(np.sum(source*target_root_u,axis=-1),-1.,1.)
    theta=np.arctan2(cn,dot);axis=_unit(cross)
    _,fallback,_,_=_basis(source,cal['palm_normal'][...,None,:],cal['palm_lateral'][...,None,:])
    antipodal=(dot<0)&(cn<=8*np.finfo(float).eps)
    axis=np.where(((cn==0)|antipodal)[...,None],fallback,axis)
    return axis,theta,dict(root_antipodal_singular=antipodal,root_near_antipodal=np.pi-theta<DEFAULT_ANTIPODAL_MARGIN_RAD,root_antipodal_margin_rad=np.pi-theta,root_coordinate_valid=~antipodal)

def _signed_bend(u,v,ref):
    cross=np.cross(u,v);norm=np.linalg.norm(cross,axis=-1);beta=np.arctan2(norm,np.sum(u*v,axis=-1))
    score=np.divide(np.sum(cross*ref,axis=-1),norm,out=np.zeros_like(norm),where=norm>0)
    sign=np.where(score<0,-1.,1.)
    # At zero/anti bend side has no unique observation; report it explicitly.
    ambiguous=(np.abs(score)<DEFAULT_SIGN_MARGIN)&(beta>1e-12)
    return sign*beta,beta,dict(sign_score=score,sign_boundary_ambiguous=ambiguous,plane_low_confidence=norm<DEFAULT_PLANE_LOWCONF_SIN,exact_collinear=norm==0)

def encode_calibrated(cal,points,*,mode='signed',root_relative=True,strict=True):
    """Same public output as encode_delta; leading axes broadcast with calibration."""
    points=_points(points,'points');n12,n23,beta0=_mode(cal,mode)
    leading=np.broadcast_shapes(cal['state'].shape[:-2],points.shape[:-2])
    finite=np.isfinite(points).all(axis=(-2,-1));safe=np.where(np.isfinite(points),points,0.)
    fingers=safe[...,1:,:].reshape(*safe.shape[:-2],5,4,3);b=np.diff(fingers,axis=-2);lengths=np.linalg.norm(b,axis=-1);u=_unit(b)
    root_bones=safe[...,ROOTS,:]-safe[...,0:1,:];root_lengths=np.linalg.norm(root_bones,axis=-1);root_u=_unit(root_bones)
    original_u=u.copy()
    root_valid=(root_lengths>EPS_LENGTH).all(axis=-1)
    valid=np.broadcast_to(cal['valid']&finite&(lengths>EPS_LENGTH).all(axis=(-2,-1))&root_valid,leading)
    if strict and not np.all(valid):raise ValueError(f'Invalid input: {int(np.size(valid)-np.count_nonzero(valid))} broadcast hands have invalid state, nonfinite target, or zero active bone')
    root_n,root_t,root_diag=_root_transport(cal,root_u)
    if root_relative:u=_rot(u,root_n[...,None,:],-root_t[...,None])
    swing,n,t,ds=_swing_encode(cal,u[...,0,:])
    ref12=_rot(n12,n,t)
    signed12,unsigned12,d12=_signed_bend(u[...,0,:],u[...,1,:],ref12)
    beta12=signed12 if mode=='signed' else unsigned12
    delta12=beta12-beta0[...,0]
    ref23=_rot(_rot(n23,n,t),ref12,delta12)
    signed23,unsigned23,d23=_signed_bend(u[...,1,:],u[...,2,:],ref23)
    beta23=signed23 if mode=='signed' else unsigned23
    delta23=beta23-beta0[...,1]
    q=np.concatenate([swing,delta12[...,None],delta23[...,None]],axis=-1).reshape(*leading,20)
    q=np.where(valid[...,None],q,np.nan)
    diagnostics=dict(valid=valid,root_relative=bool(root_relative),target_root_zero=(root_lengths<=EPS_LENGTH).any(axis=-1),target_unsigned_angles=np.stack([_angle(root_u,original_u[...,0,:]),_angle(original_u[...,0,:],original_u[...,1,:]),_angle(original_u[...,1,:],original_u[...,2,:])],axis=-1),normalized_first_directions=u[...,0,:],root_transport=root_diag,target_finite=finite,target_zero_active_bone=(lengths<=EPS_LENGTH).any(axis=(-2,-1)),target_unsigned_bends=np.stack([unsigned12,unsigned23],axis=-1),target_signed_bends=np.stack([signed12,signed23],axis=-1),signed_reference_scores=np.stack([d12['sign_score'],d23['sign_score']],axis=-1),signed_boundary_ambiguous=np.stack([d12['sign_boundary_ambiguous'],d23['sign_boundary_ambiguous']],axis=-1),target_plane_low_confidence=np.stack([d12['plane_low_confidence'],d23['plane_low_confidence']],axis=-1),target_plane_exact_collinear=np.stack([d12['exact_collinear'],d23['exact_collinear']],axis=-1),state=cal['diagnostics'],**ds)
    return dict(q=q,calibration=cal,diagnostics=diagnostics,mode=mode,root_relative=bool(root_relative))

def encode_delta(state,points,*,mode='signed',root_relative=True,strict=True):
    """Encode broadcast state/target pairs; q radians has trailing shape (20,)."""
    return encode_calibrated(calibrate(state,strict=strict),points,mode=mode,root_relative=root_relative,strict=strict)

def decode_calibrated(cal,q,*,mode='signed',strict=True,return_diagnostics=False):
    q=_q(q);n12,n23,beta0=_mode(cal,mode);leading=np.broadcast_shapes(cal['state'].shape[:-2],q.shape[:-1])
    valid=np.broadcast_to(cal['valid']&np.isfinite(q).all(axis=-1),leading)
    if strict and not np.all(valid):raise ValueError('Invalid calibration or nonfinite q')
    safe=np.where(np.isfinite(q),q,0.).reshape(*q.shape[:-1],5,4)
    n,t=_swing_decode(cal,safe[...,:2])
    v=_rot(cal['u'],n[...,None,:],t[...,None])
    ref12=_rot(n12,n,t);v23=_rot(v[...,1:,:],ref12[...,None,:],safe[...,2,None])
    ref23=_rot(_rot(n23,n,t),ref12,safe[...,2])
    v3=_rot(v23[...,1,:],ref23,safe[...,3]);directions=np.stack([v[...,0,:],v23[...,0,:],v3],axis=-2)
    points=np.broadcast_to(cal['state'],(*leading,21,3)).copy()
    moving=np.cumsum(directions*cal['lengths'][...,None],axis=-2)+cal['roots'][...,None,:]
    points[...,MOVING,:]=moving.reshape(*leading,15,3)
    # Exact zero-delta preservation, including avoiding accumulated FP rounding.
    zero=np.broadcast_to(np.all(q==0,axis=-1),leading)
    points=np.where(zero[...,None,None],np.broadcast_to(cal['state'],points.shape),points)
    points=np.where(valid[...,None,None],points,np.nan)
    if not return_diagnostics:return points
    beta=beta0+safe[...,2:]
    limit=np.pi if mode=='signed' else np.pi
    beta_out=np.any((np.abs(beta)>limit+1e-12) if mode=='signed' else ((beta< -1e-12)|(beta>np.pi+1e-12)),axis=-1)
    return dict(points=points,diagnostics=dict(valid=valid,direction_log_outside_principal_chart=t>np.pi+1e-12,bend_target_outside_principal_range=beta_out,note='No hard clipping. Out-of-range arbitrary predictions may fold geometrically; encoded source labels satisfy their principal angle definitions.'))

def decode_delta(state,q,*,mode='signed',strict=True,return_diagnostics=False):
    """Decode (...,20) radians using fixed state roots and lengths; no wrist pose."""
    return decode_calibrated(calibrate(state,strict=strict),q,mode=mode,strict=strict,return_diagnostics=return_diagnostics)

def joint_bend_angles(points,*,strict=True):
    """Unsigned geometry angles (...,5,3), radians: root and two internal angles.

Edges are wrist->finger root, then the three finger bones. This function does
not infer anatomical Euler angles or axial twists. Invalid hands raise unless
strict=False, in which case all their returned angles are NaN.
"""
    p=_points(points,'points');finite=np.isfinite(p).all(axis=(-2,-1))
    safe=np.where(np.isfinite(p),p,0.);f=safe[...,1:,:].reshape(*p.shape[:-2],5,4,3)
    edges=np.concatenate([(f[...,0,:]-safe[...,0,None,:])[...,None,:],np.diff(f,axis=-2)],axis=-2)
    lengths=np.linalg.norm(edges,axis=-1);valid=finite&(lengths>EPS_LENGTH).all(axis=(-2,-1))
    if strict and not np.all(valid):raise ValueError('Nonfinite points or zero wrist, root or finger bone')
    u=_unit(edges);angles=_angle(u[...,:-1,:],u[...,1:,:])
    return np.where(valid[...,None,None],angles,np.nan)
