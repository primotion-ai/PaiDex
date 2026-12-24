"""Column-vector transforms; OpenCV optical axes are +x right, +y down, +z forward."""
import numpy as np
from scipy.spatial.transform import Rotation
def world_T_optical(meta):
 r=meta['camera_randomization'];m=r['cameras']['main']
 assert 'OpenGL camera local' in r['coordinate_convention'] and m['sensor']=='head_camera'
 assert r['sampling'].startswith('once per trajectory') and m['position_readback_max_error_m']<1e-4 and m['quaternion_readback_max_error']<1e-4
 def mat(q):
  q=np.asarray(q).reshape(4);return Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
 pose=m['initial_pose'];t=np.array(pose['applied_position_m']).reshape(3);R=mat(pose['applied_quaternion_wxyz'])
 nr=mat(pose['nominal_quaternion_wxyz']);nt=np.array(pose['nominal_position_m']).reshape(3)
 np.testing.assert_allclose(t,nt+nr@np.array(m['translation_m']),atol=2e-5)
 np.testing.assert_allclose(R,nr@mat(m['quaternion_wxyz']),atol=2e-5)
 out=np.eye(4);out[:3,3]=t;out[:3,:3]=R@np.diag([1,-1,-1]);return out
def transform58(x,T):
 x=np.asarray(x);s=x.reshape(*x.shape[:-1],2,29);v=s.copy()
 for k in (0,3,6):v[...,k:k+3]=s[...,k:k+3]@T[:3,:3].T
 v[...,:3]+=T[:3,3]
 return v.reshape(x.shape).astype('f')

def fixed_camera(path):
    """One global optical-to-world calibration, loaded once per policy."""
    from pathlib import Path
    import json
    path = Path(path)
    T = np.array(json.loads(path.read_text())["world_T_head_optical"],dtype=np.float64)
    if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):
        raise ValueError("Malformed fixed camera")
    R = T[:3,:3]
    if not np.allclose(R.T @ R,np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(R),1):
        raise ValueError("Invalid rotation")
    T.setflags(write=False)
    return T
