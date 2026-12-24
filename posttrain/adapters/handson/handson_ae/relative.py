"""Bimanual 58-vector, per-hand relative SE(3) at the observation and absolute fingers."""
import numpy as np
def mat(s):
    x=s[...,3:6];y=s[...,6:9]
    return np.stack((x,y,np.cross(x,y)),axis=-1)
def relative(anchor,targets):
    s=anchor.reshape(*anchor.shape[:-1],2,29)[...,None,:,:]
    y=targets.reshape(*targets.shape[:-1],2,29)
    inv=mat(s).swapaxes(-1,-2)
    dp=(inv@(y[...,:3]-s[...,:3])[...,None])[...,0];rot=inv@mat(y)
    return np.concatenate((dp,rot[...,0],rot[...,1],y[...,9:]),axis=-1).reshape(targets.shape).astype('f')
def absolute(anchor,targets):
    s=anchor.reshape(*anchor.shape[:-1],2,29)[...,None,:,:]
    y=targets.reshape(*targets.shape[:-1],2,29)
    rot=mat(s);d=(rot@y[...,:3,None])[...,0]+s[...,:3];r=rot@mat(y)
    return np.concatenate((d,r[...,0],r[...,1],y[...,9:]),axis=-1).reshape(targets.shape).astype('f')
