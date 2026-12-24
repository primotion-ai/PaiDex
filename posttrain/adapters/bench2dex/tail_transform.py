"""Training and rollout share the same physical frame spacing and target map."""
import numpy as np
from posttrain.data.joint58_frame import absolute_to_delta
from posttrain.data.wrist_stepwise import StepwiseWristNormalizer

TAIL='wrist_xyz_rot6_relative_sqrt_after_2_v1'
def squash(x):
    # C1 at +/-2. Same coordinates as the old pretrained representation inside.
    a=np.abs(x)
    return np.where(a<=2,x,np.sign(x)*2*np.sqrt(np.maximum(a-1.,1.)))

def restore(y):
    a=np.abs(y)
    return np.where(a<=2,y,np.sign(y)*(1.+np.square(y*.5)))

class TailAction(StepwiseWristNormalizer):
    def encode(self,values,mask=None,*,anchor=None):
        if mask is not None or anchor is None or values.shape!=(32,58):
            raise ValueError('Expected StepCodec pre-masked future, with current state')
        x=self.base.encode(values).astype(np.float64)
        d=absolute_to_delta(values,anchor)
        x[:,self.wrist]=squash(d[:,self.wrist]/self.wrist_scale)
        return x.astype(np.float32)
    def decode(self,values):
        y=np.array(values,copy=True,dtype=np.float64)
        y[...,self.wrist]=restore(y[...,self.wrist])
        return super().decode(y)

def attach(codec):
    codec.base['action']=TailAction(codec.base['action'].stats,'action')
    return codec
