"""Stepwise action scales; clipping applies to encoder inputs/targets, not decoded output."""
import json
import numpy as np
import torch

def load_stats(path):
    s=json.load(open(path))
    if s.get('normalization_version')!='stepwise_wrist_v1' or s.get('rotation_delta_convention')!='six_columns_R0_transpose_Rt_minus_identity':
        raise ValueError('Wrong stepwise normalization contract')
    result={}
    for kind,shape in [('action',(32,58)),('state',(58,))]:
        for field in ['offset','scale','clip']:
            a=np.asarray(s[kind+'_'+field],dtype=np.float32)
            expected=(58,) if field=='clip' else shape
            if a.shape!=expected or not np.isfinite(a).all() or (field!='offset' and not (a>0).all()):raise ValueError('Invalid '+kind+'_'+field)
            result[kind+'_'+field]=a
    return result

def encode(values,norm,kind,clip=True):
    z=(values-norm[kind+'_offset'])/norm[kind+'_scale']
    if not clip:return z
    bound=norm[kind+'_clip']
    if isinstance(z,torch.Tensor):return torch.maximum(torch.minimum(z,bound),-bound)
    return np.clip(z,-bound,bound)

def decode(values,norm,kind='action'):
    return values*norm[kind+'_scale']+norm[kind+'_offset']
