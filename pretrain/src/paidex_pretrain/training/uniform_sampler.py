"""Exact randperm with immutable, shared, RNG-state-keyed disk cache."""
import os,json,hashlib,tempfile,fcntl,shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Sampler

class ChunkedRandomSampler(Sampler):
    def __init__(self,data_source,generator,chunk_size=65536,cache_dir=None,selection_sha256=None):
        self.data_source=data_source;self.generator=generator;self.chunk_size=chunk_size
        self.cache_dir=Path(cache_dir) if cache_dir else None;self.selection_sha256=selection_sha256
        if self.cache_dir and not selection_sha256:raise ValueError('Cached sampler requires explicit sample-selection identity')
    def __len__(self):return len(self.data_source)
    def __iter__(self):
        n=len(self);dtype=torch.int32 if n<2**31 else torch.int64
        if self.cache_dir is None:
            permutation=torch.randperm(n,generator=self.generator,dtype=dtype)
        else:
            identity=dict(schema=1,n=n,dtype=str(dtype),torch_version=torch.__version__,selection_sha256=self.selection_sha256,
                rng_before_sha256=hashlib.sha256(self.generator.get_state().numpy().tobytes()).hexdigest())
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            self.cache_dir.mkdir(parents=True,exist_ok=True);target=self.cache_dir/key
            with (self.cache_dir/(key+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                hit=(target/'READY.json').exists()
                if not hit:
                    tmp=Path(tempfile.mkdtemp(prefix='.building-',dir=self.cache_dir))
                    try:
                        print(json.dumps(dict(sampler_cache='build_once',key=key,n=n)),flush=True)
                        p=torch.randperm(n,generator=self.generator,dtype=dtype)
                        np.save(tmp/'permutation.npy',p.numpy(),allow_pickle=False)
                        np.save(tmp/'rng_after.npy',self.generator.get_state().numpy(),allow_pickle=False)
                        (tmp/'READY.json').write_text(json.dumps(identity,sort_keys=True));tmp.rename(target)
                        del p
                    except BaseException:
                        shutil.rmtree(tmp,ignore_errors=True);raise
                if json.loads((target/'READY.json').read_text())!=identity:raise ValueError('Permutation cache identity mismatch')
                permutation=np.load(target/'permutation.npy',mmap_mode='r',allow_pickle=False)
                assert permutation.shape==(n,) and permutation.dtype==np.dtype('int32' if n<2**31 else 'int64')
                self.generator.set_state(torch.from_numpy(np.load(target/'rng_after.npy',allow_pickle=False)))
                print(json.dumps(dict(sampler_cache='hit' if hit else 'built',key=key,n=n,path=str(target))),flush=True)
        for start in range(0,n,self.chunk_size):yield from permutation[start:start+self.chunk_size].tolist()
