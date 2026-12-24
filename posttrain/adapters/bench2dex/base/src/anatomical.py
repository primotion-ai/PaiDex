"""Wuji-order hand targets and dual-arm FK/IK (radians)."""
import json
import numpy as np
import yaml
import h5py
from posttrain.adapters.bench2dex.base.src.prepare import P, M, DATA, write_json
from posttrain.adapters.bench2dex.base.src.eef import Arm,derive

LAYOUT = 'paidex_eef_wuji20_wrist4_v1'
WIDTH = 67
STATE_WIDTH = 62
SIDES = ('left', 'right')
# TouchWAM anatomical indices in the original Paidex chain20.ANGLE_NAMES order.
FINGER = (0,1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,18,19,20,21)
MAP_FILE = P/'config/bench2dex-paidex-slots.json'
NORM_FILE = P/'config/reference-normalization.json'

class Codec:
    def __init__(self, spec, stats, paidex):
        rows=spec['hands']
        if spec['native_names']!=stats['names']: raise ValueError('Native joint order mismatch')
        self.n=len(stats['names']);self.arms=[Arm(a) for a in spec['arms']]
        self.idx=[r['index'] for r in rows];self.slot=np.array([r['slot'] for r in rows])
        self.sign=np.array([r['sign'] for r in rows],dtype='f')
        self.mask=np.array(spec['mask'],dtype=bool);self.affine={}
        assert sorted(self.idx+self.arms[0].idx+self.arms[1].idx)==list(range(self.n))
        extra=self.slot>=58
        for k in ('state','action'):
            c=np.zeros(WIDTH,dtype='f');s=np.ones(WIDTH,dtype='f')
            c[:58]=paidex[k+'_offset'];s[:58]=paidex[k+'_scale']
            c[self.slot[extra]]=(np.asarray(stats[k]['center'])[self.idx]*self.sign)[extra]
            s[self.slot[extra]]=np.asarray(stats[k]['scale'])[self.idx][extra]
            assert np.all(s>0)
            self.affine[k]=c,s
    def encode(self,q,k):
        q=np.asarray(q,dtype='f')
        if q.shape[-1]!=self.n:raise ValueError('Wrong native width')
        o=np.zeros((*q.shape[:-1],WIDTH),dtype='f')
        o[...,self.slot]=q[...,self.idx]*self.sign
        for i,arm in enumerate(self.arms):o[...,29*i:29*i+9]=arm.encode(q,limit=k=="action")
        c,s=self.affine[k];o=np.where(self.mask,(o-c)/s,0)
        return o[..., :STATE_WIDTH] if k=='state' else o
    def decode(self,y,seed,k='action'):
        if y.ndim!=2 or y.shape[-1]!=WIDTH or not np.isfinite(y).all():raise ValueError('Expected finite [T,67] actions')
        seed=np.asarray(seed);assert seed.shape==(self.n,)
        c,s=self.affine[k];raw=y*s+c;out=np.empty((len(y),self.n),dtype='f')
        out[:,self.idx]=raw[:,self.slot]*self.sign
        for i,arm in enumerate(self.arms):
            q=seed[arm.idx]
            for t,p in enumerate(raw[:,29*i:29*i+9]):
                q=arm.solve(p,q);out[t,arm.idx]=q
        return out

def codecs(stats, folder=None):
    table=json.loads(((folder/MAP_FILE.name) if folder else MAP_FILE).read_text())
    norm=json.loads(((folder/NORM_FILE.name) if folder else NORM_FILE).read_text())
    assert table['version']==LAYOUT and norm['representation']=='bimanual_wuji_joint58_absolute_B_v1'
    return {r:Codec(table['robots'][r],st,norm) for r,st in stats.items()}

