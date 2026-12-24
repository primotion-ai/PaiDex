"""Relative observation-t0 wrist9, absolute finger20, baseline absolute state58."""
import numpy as np
from .joint58_frame import Joint58Normalizer, absolute_to_delta, restore_absolute

class StepwiseWristNormalizer:
    action_delta_mode = 'observation_wrist_only'
    def __init__(self, stats, kind='action'):
        self.stats, self.kind = stats, kind
        baseline = dict(stats); spec = baseline.pop('wrist_stepwise')
        self.base = Joint58Normalizer(baseline, kind)
        self.offset, self.scale = self.base.offset, self.base.scale
        self.low, self.high = self.base.low, self.base.high
        self.wrist = np.asarray(list(range(9))+list(range(29,38)))
        xyz = np.asarray(spec['xyz_scale'],dtype=np.float64)
        rot = np.asarray(spec['rotation_scale'],dtype=np.float64)
        if xyz.shape!=(32,2,3) or rot.shape!=(32,2):raise ValueError('Expected step-wise XYZ [32,2,3], rotation [32,2]')
        self.wrist_scale = np.concatenate([xyz, np.repeat(rot[...,None],6,axis=-1)],axis=-1).reshape(32,18)
        if not np.isfinite(self.wrist_scale).all() or (self.wrist_scale<.001).any():raise ValueError('Invalid wrist scales')
        self.clip = float(spec.get('clip',2.))
        if self.clip != 2.:raise ValueError('Expected wrist clip +/-2')
        if spec['rotation_convention']!='R0.T @ Rt':raise ValueError('Wrong relative rotation convention')
    def encode(self, values, mask=None, *, anchor=None):
        if self.kind=='state':return self.base.encode(values,mask)
        values=np.asarray(values)
        if values.shape[-2:]!=(32,58) or anchor is None:raise ValueError('Relative wrist targets require raw absolute58 observation anchor')
        safe=values if mask is None else np.where(mask,values,0.)
        # Invalid future wrist rotations use identity, then receive zero loss mask.
        safe=np.array(safe,copy=True)
        if mask is not None:
            for off in [0,29]:
                valid=np.asarray(mask)[...,off:off+29].all(-1)
                safe[...,off+3:off+9]=np.where(valid[...,None],safe[...,off+3:off+9],[1,0,0,0,1,0])
        anchor=np.broadcast_to(np.asarray(anchor),safe.shape[:-2]+(58,))
        delta=absolute_to_delta(safe,anchor)
        result=self.base.encode(safe).astype(np.float64)
        result[...,self.wrist]=np.clip(delta[...,self.wrist]/self.wrist_scale,-self.clip,self.clip)
        if mask is not None:result=np.where(mask,result,0.)
        return result.astype(np.float32)
    def decode(self, values):
        if self.kind=='state':return self.base.decode(values)
        values=np.asarray(values)
        if values.shape[-2:]!=(32,58):raise ValueError('Step-wise decode requires full 32-frame action chunk')
        result=self.base.decode(values)
        result[...,self.wrist]=values[...,self.wrist]*self.wrist_scale
        return result
    def restore(self, mixed, anchor):
        """Restore wrist only. Finger dimensions already are absolute joint angles."""
        anchor=np.broadcast_to(np.asarray(anchor),np.shape(mixed)[:-2]+(58,))
        result=restore_absolute(mixed,anchor)
        fingers=np.asarray(list(range(9,29))+list(range(38,58)))
        result[...,fingers]=np.asarray(mixed)[...,fingers]
        return result
    def decode_absolute(self, values, anchor):return self.restore(self.decode(values),anchor)
