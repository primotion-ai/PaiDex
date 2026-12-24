"""Affine head9 normalization in packed units (already /0.03m and /0.1)."""
import numpy as np

class HeadNormalizer:
    def __init__(self, stats):
        lo=np.asarray(stats['q01'],dtype=np.float64)
        hi=np.asarray(stats['q99'],dtype=np.float64)
        if lo.shape!=(9,) or hi.shape!=(9,) or not np.isfinite([lo,hi]).all() or np.any(hi<lo):
            raise ValueError('Invalid head9 quantiles')
        if stats.get('affine_input')!='packed head_motion' or stats.get('affine_clipping') is not False:
            raise ValueError('Head normalization must use unclipped packed head_motion')
        self.offset=((lo+hi)/2).astype(np.float32)
        self.scale=np.maximum((hi-lo)/2,float(stats.get('scale_floor',1e-6))).astype(np.float32)
        if np.any(self.scale<=0):raise ValueError('Nonpositive head normalization scale')
        for key,value in [('offset',self.offset),('scale',self.scale)]:
            if key in stats and not np.allclose(value,stats[key],rtol=1e-6,atol=1e-7):
                raise ValueError('Inconsistent head normalization '+key)
    def _affine(self,x):
        if x.shape[-1]!=9:raise ValueError('Expected head9')
        if hasattr(x,'new_tensor'):return x.new_tensor(self.offset),x.new_tensor(self.scale)
        return self.offset,self.scale
    def encode(self,x):
        offset,scale=self._affine(x);return (x-offset)/scale
    def decode(self,x):
        offset,scale=self._affine(x);return x*scale+offset
