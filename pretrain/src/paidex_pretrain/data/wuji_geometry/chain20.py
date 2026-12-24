"""Human state-calibrated chain with Wuji joint order / relative rotation axes.

Not the robot FK: root rotations are co-located and all three visible bones are
straight local -Z links with lengths from state. Four fingers use ideal X-Y-X-X
axes; thumb keeps URDF joint-2/3/4 origin rotations and handed axis signs.
Arrays: state (...,21,3), q (...,20); specify sides broadcasting to state leading
shape, e.g. ['left','right'] for (B,1,2,21,3). Input points must share state wrist
coordinates; align_wrist / restore_wrist are provided separately.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from . import planar20 as p

VERSION = 'wuji_state_chain_anglefirst_v2'
ROOTS, TIPS, FINGERS = p.ROOTS, p.TIPS, p.FINGERS
ANGLE_NAMES = tuple(f'{f}.{n}' for f in FINGERS for n in
                    (('cmc_flex','cmc_abd','mcp','ip') if f=='thumb' else
                     ('mcp_flex','mcp_abd','pip','dip')))
align_wrist, restore_wrist = p.align_wrist, p.restore_wrist
wrap = lambda x: (x+np.pi)%(2*np.pi)-np.pi


def _rpy_matrix(rpy):
    roll,pitch,yaw=rpy
    cr,sr=np.cos(roll),np.sin(roll)
    cp,sp=np.cos(pitch),np.sin(pitch)
    cy,sy=np.cos(yaw),np.sin(yaw)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                     [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],
                     [-sp,cp*sr,cp*cr]])


def _prior(side):
    root=ET.parse(Path(__file__).parent/'assets'/f'{side}.urdf').getroot()
    joint=[j for j in root.findall('joint') if j.get('type')=='revolute']
    assert len(joint)==20
    axes=np.array([np.fromstring(j.find('axis').get('xyz'),sep=' ') for j in joint]).reshape(5,4,3)
    rotations=np.array([_rpy_matrix(np.fromstring(j.find('origin').get('rpy'),sep=' ')) for j in joint]).reshape(5,4,3,3)
    roots=np.array([np.fromstring(joint[f*4].find('origin').get('xyz'),sep=' ') for f in range(5)])
    # Geometric root frames, constructed exactly as the human state frames.
    lateral=p._unit(roots[4]-roots[1]); long=p._unit(roots[2])
    z=p._unit(np.cross(lateral,long)); y=p._unit(roots-np.sum(roots*z,axis=-1,keepdims=True)*z)
    geometric=np.stack((p._unit(np.cross(y,z)),y,np.broadcast_to(z,y.shape)),axis=-1)
    thumb_prior=geometric[0].T@rotations[0,0]
    relative=np.broadcast_to(np.eye(3),(5,4,3,3)).copy()
    relative[0,1:]=rotations[0,1:]
    # Four-finger axes idealized as parallel flexion hinges, including removing
    # right pinky's paired 3.6273e-5 rad manufacturing fixed-frame twists.
    return axes,relative,thumb_prior


PRIORS={s:_prior(s) for s in ('left','right')}
# First bone's X component before the first flexion rotation is
# -r*sin(q_abd + phi). Choose its monotone branch containing q_abd=0.
# The mirrored thumb origin rotations have the same phi on both sides.
THUMB_ABD_OFFSET=float(np.arctan2(PRIORS['right'][1][0,1,0,2],PRIORS['right'][1][0,1,0,0]))
assert np.isclose(THUMB_ABD_OFFSET,np.arctan2(PRIORS['left'][1][0,1,0,2],PRIORS['left'][1][0,1,0,0]))




def calibrate_geometry(state, sides):
    state=p._points(state); cal=p.calibrate(state)
    sides=np.broadcast_to(np.asarray(sides),state.shape[:-2])
    if not np.isin(sides,['left','right']).all(): raise ValueError('sides must be left/right')
    right=sides=='right'
    axes=np.where(right[...,None,None,None],PRIORS['right'][0],PRIORS['left'][0])
    relative=np.where(right[...,None,None,None,None],PRIORS['right'][1],PRIORS['left'][1])
    # Mapping local (-X,-Y,-Z) to (state X,state Z,state Y). With actual URDF
    # ±X axes, positive four-finger flexion is +state-Z left / -state-Z right.
    basis=np.array([[-1.,0,0],[0,0,-1.],[0,-1.,0]])
    frames=cal['frames']@basis
    thumb_prior=np.where(right[...,None,None],PRIORS['right'][2],PRIORS['left'][2])
    frames[...,0,:,:]=cal['frames'][...,0,:,:]@thumb_prior
    cal.update(version=VERSION,frames=frames,axes=axes,relative=relative,sides=sides.copy())
    cal.pop('state_diagnostics',None)
    cal.pop('state_angles',None)  # Never expose angles from the old joint order.
    return cal


def _rotation(axis,q):
    axis=np.broadcast_to(axis,(*q.shape,3))
    x,y,z=np.moveaxis(axis,-1,0); zero=np.zeros_like(x)
    skew=np.stack((zero,-z,y,z,zero,-x,-y,x,zero),axis=-1).reshape(*q.shape,3,3)
    outer=axis[..., :,None]*axis[...,None,:]
    c=np.cos(q)[...,None,None];s=np.sin(q)[...,None,None]
    return c*np.eye(3)+(1-c)*outer+s*skew

def directions(cal,q,jacobian=False):
    """Local-frame FK and analytic 9x4 direction Jacobian, one unit per bone."""
    q=np.asarray(q,dtype=float)
    if q.shape[-1]!=20 or not np.isfinite(q).all(): raise ValueError('finite (...,20) radians required')
    q=q.reshape(*q.shape[:-1],5,4)
    R=np.broadcast_to(np.eye(3),(*q.shape[:-1],3,3))
    axes=[]; unit=[]
    for j in range(4):
        R=R@cal['relative'][...,j,:,:]
        axes.append((R@cal['axes'][...,j,:,None])[...,0])
        R=R@_rotation(cal['axes'][...,j,:],q[...,j])
        if j>=1: unit.append(-R[..., :,2])
    u=np.stack(unit,axis=-2)
    if not jacobian:return u
    J=np.zeros((*u.shape,4))
    for bone in range(3):
        for j in range(bone+2):J[...,bone,:,j]=np.cross(axes[j],u[...,bone,:])
    return u,J

def decode_absolute(cal,q):
    u=directions(cal,q)@np.swapaxes(cal['frames'],-1,-2)
    moving=cal['roots'][...,None,:]+np.cumsum(u*cal['lengths'][...,None],axis=-2)
    chain=np.concatenate((np.broadcast_to(cal['roots'][...,None,:],(*moving.shape[:-2],1,3)),moving),axis=-2)
    out=np.empty((*chain.shape[:-3],21,3));out[...,0,:]=cal['wrist'];out[...,1:,:]=chain.reshape(*chain.shape[:-3],20,3)
    return out

def decode_torch(cal,angles,*,relative=False,variant='A'):
    """Differentiable FK, constant state calibration, no clipping or CPU copies of q."""
    import torch
    if angles.shape[-1]!=20 or not angles.is_floating_point():raise ValueError('float (...,20) required')
    def tensor(key):return torch.as_tensor(np.array(cal[key],copy=True),dtype=angles.dtype,device=angles.device)
    if relative:angles=angles+tensor(f'state_angles_{variant}')
    q=angles.reshape(*angles.shape[:-1],5,4)
    axes=tensor('axes');fixed=tensor('relative')
    R=torch.eye(3,dtype=q.dtype,device=q.device).expand(*q.shape[:-1],3,3)
    units=[]
    for j in range(4):
        axis=axes[...,j,:].expand(*q.shape[:-1],3);x,y,z=axis.unbind(-1);zero=torch.zeros_like(x)
        K=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(*q.shape[:-1],3,3)
        c=q[...,j,None,None].cos();s=q[...,j,None,None].sin()
        rotation=c*torch.eye(3,dtype=q.dtype,device=q.device)+(1-c)*axis[..., :,None]*axis[...,None,:]+s*K
        R=R@fixed[...,j,:,:]@rotation
        if j>=1:units.append(-R[..., :,2])
    u=torch.stack(units,-2)@tensor('frames').transpose(-1,-2)
    moving=tensor('roots')[...,None,:]+(u*tensor('lengths')[...,None]).cumsum(-2)
    chain=torch.cat((tensor('roots')[...,None,:].expand(*moving.shape[:-2],1,3),moving),-2)
    return torch.cat((tensor('wrist').expand(*chain.shape[:-3],3)[...,None,:],chain.reshape(*chain.shape[:-3],20,3)),-2)

def palmar_penalty_torch(angles):
    """Squared negative absolute flexion for four fingers; use absolute q, not delta."""
    import torch
    q=angles.reshape(*angles.shape[:-1],5,4)[...,1:,:]
    return torch.relu(-q[..., [0,2,3]]).square().mean()
