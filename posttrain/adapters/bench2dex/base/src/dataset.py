import io,json
from bisect import bisect_right
from collections import OrderedDict
from functools import lru_cache
import h5py,numpy as np,torch
from PIL import Image
from posttrain.adapters.bench2dex.base.src.prepare import CAMS,D,H,M,DATA

def picture(im):
 return im.convert('RGB').resize((256,256),Image.Resampling.BICUBIC)
def norm(v,st):
 return (v-np.asarray(st['center'],dtype='f'))/np.asarray(st['scale'],dtype='f')
def padded(v):
 out=np.zeros((*v.shape[:-1],D),dtype='f');out[...,:v.shape[-1]]=v;return out
def instruction(robot,prompt): return f'Robot: {robot}. {prompt}'
