"""Direct action-space errors only; no FK or EEF conversion."""
import numpy as np
def six_to_rotation(six):
    six=np.asarray(six,dtype=np.float64)
    a,b=six[...,:3],six[...,3:]
    if not np.isfinite(six).all() or np.any(np.linalg.norm(a,axis=-1)<=1e-12): raise ValueError('Invalid first rotation column')
    a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b-np.sum(a*b,axis=-1,keepdims=True)*a
    if np.any(np.linalg.norm(b,axis=-1)<=1e-12): raise ValueError('Degenerate rotation columns')
    b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.stack([a,b,np.cross(a,b)],axis=-1)
METRICS=('wrist_mm','rotation_deg','joint_mae_deg')
def per_hand_errors(pred,target,anchor=None,mask=None):
    p=pred.reshape(-1,32,2,29);t=target.reshape(-1,32,2,29)
    if mask is not None:
        p=p.copy();t=t.copy()
        p[~mask]=t[~mask]=np.array([0,0,0,1,0,0,0,1,0]+[0]*20)
    wrist=np.linalg.norm(p[...,:3]-t[...,:3],axis=-1)*1000
    rp=six_to_rotation(p[...,3:9]);rt=six_to_rotation(t[...,3:9])
    rel=np.swapaxes(rp,-1,-2)@rt
    angle=np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)))
    joint=np.abs(p[...,9:]-t[...,9:]).mean(-1)*180/np.pi
    return np.stack([wrist,angle,joint],-1)
