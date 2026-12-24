from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,numpy as np
from posttrain.adapters.bench2dex.base.src.prepare import M,write_json
from posttrain.adapters.bench2dex.base.src.anatomical import codecs
O=Path(__file__).resolve().parent
ROWS=json.loads((M/'episodes.json').read_text());CS=codecs(json.loads((M/'normalization.json').read_text()))
XYZ=[0,1,2,29,30,31];ROT=[3,4,5,6,7,8,32,33,34,35,36,37]
def rot(v):
 a=v[...,:3];b=v[...,3:];return np.stack((a,b,np.cross(a,b)),axis=-1)
def delta(s,a):
 s=s.reshape(*s.shape[:-1],2,9) if s.shape[-1]==18 else np.stack((s[...,:9],s[...,29:38]),axis=-2)
 a=a.reshape(*a.shape[:-1],2,9) if a.shape[-1]==18 else np.stack((a[...,:9],a[...,29:38]),axis=-2)
 rr=np.swapaxes(rot(s[...,3:]),-1,-2)@rot(a[...,3:]);return a[...,:3]-s[...,:3],np.concatenate([rr[...,0],rr[...,1]],-1)-np.array([1,0,0,0,1,0],dtype='f')
def prep(i):
 r=ROWS[i];c=CS[r['robot']];out=O/'numeric'/f'{i}.npz'
 with np.load(M/r['numeric']) as z:
  good=z['valid'];a=np.zeros((len(good),67),'f');s=np.zeros((len(good),62),'f')
  for k,buf in [('action',a),('state',s)]:
   v=z[k][good];buf[np.ix_(good,c.slot)]=v[:,c.idx]*c.sign
   for h,arm in enumerate(c.arms):buf[good,29*h:29*h+9]=arm.encode(v,limit=k=='action')
  np.savez(out,s=s,a=a,good=good,starts=z['starts'])
