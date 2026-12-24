"""Right-first EEF52 in simulation world <-> left-first 6D world rotations."""
import numpy as np
from scipy.spatial.transform import Rotation
REP='handson_observation_wrist_relative_absolute_fingers58'
def encode(x):
    x=np.asarray(x)
    if x.shape[-1]!=52 or not np.isfinite(x).all(): raise ValueError('Expected finite EEF52')
    s=x.reshape(*x.shape[:-1],2,26)[...,::-1,:]
    m=Rotation.from_rotvec(s[...,3:6].reshape(-1,3)).as_matrix().reshape(*s.shape[:-1],3,3)
    return np.concatenate((s[...,:3],m[...,0],m[...,1],s[...,6:]),-1).reshape(*x.shape[:-1],58).astype('f')
def decode(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape[-1]!=58 or not np.isfinite(x).all(): raise ValueError('Expected finite model action')
    s=x.reshape(*x.shape[:-1],2,29)[...,::-1,:]
    unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
    a=unit(s[...,3:6]); b=unit(s[...,6:9]-(s[...,6:9]*a).sum(-1,keepdims=True)*a)
    if (np.linalg.norm(a,axis=-1)<0.99).any() or (np.linalg.norm(b,axis=-1)<0.99).any():raise ValueError('Degenerate predicted palm rotation')
    mat=np.stack((a,b,np.cross(a,b)),-1)
    rv=Rotation.from_matrix(mat.reshape(-1,3,3)).as_rotvec().reshape(*s.shape[:-1],3)
    return np.concatenate((s[...,:3],rv,s[...,9:]),-1).reshape(*x.shape[:-1],52).astype('f')
class Affine:
    def __init__(self,stats,key):
        assert stats['representation']==REP
        self.offset=np.array(stats[key+'_offset'],dtype='f');self.scale=np.array(stats[key+'_scale'],dtype='f')
        assert self.offset.shape==self.scale.shape==((32,58) if key=='action' else (58,)) and np.all(self.scale>0)
    def apply(self,x):return (x-self.offset)/self.scale
    def invert(self,x):return x*self.scale+self.offset
