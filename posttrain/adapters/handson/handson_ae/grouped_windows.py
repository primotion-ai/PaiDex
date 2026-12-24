"""Shuffle trajectory-local groups and read a CPU minibatch by episode and keyframe."""
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
import json,os
import av,numpy as np,torch
from PIL import Image
from torch.utils.data import Sampler,get_worker_info
from .data import HandsOnFrames
from .cameras import CAMERAS

class ShuffledEpisodeGroups(Sampler):
    def __init__(self,lengths,seed,start,stop,group_size=4):
        self.lengths=np.asarray(lengths,dtype=np.int64); self.n=int(self.lengths.sum())
        self.seed,self.start,self.stop=map(int,(seed,start,stop));self.group_size=int(group_size)
        if self.group_size!=4 or min(self.lengths)<1 or not 0<=start<stop or self.n>=2**31:
            raise ValueError('Invalid window/group bounds')
    def __len__(self):return self.stop-self.start
    def set_task_weights(self,tasks,weights):
        if len(tasks)!=len(self.lengths) or set(weights)-set(tasks):
            raise ValueError("Unknown task or missing episode")
        if not all(0<float(w)<=1 for w in weights.values()):
            raise ValueError("Only downsampling is supported")
        self.weighted_tasks=[]
        self.counts={}
        for task in sorted(set(tasks)):
            ix=np.flatnonzero(np.asarray(tasks,dtype=object)==task)
            cumulative=np.cumsum(self.lengths[ix])
            total=int(cumulative[-1])
            keep=round(total*weights.get(task,1.0))
            if keep<1:raise ValueError(task)
            if keep<total:self.weighted_tasks.append((ix,cumulative,keep,total))
            self.counts[task]=keep
        self.n=sum(self.counts.values())
        return {key:num/self.n for key,num in self.counts.items()}
    def epoch_groups(self,epoch):
        g=torch.Generator().manual_seed(self.seed+epoch); k=self.group_size
        sizes=self.lengths.copy()
        for ix,cumulative,keep,total in getattr(self,'weighted_tasks',()):
            shift=int(torch.randint(total,(),generator=g))
            sizes[ix]=np.diff((cumulative*keep+shift)//total,prepend=0)
        groups=np.full((int(((sizes+k-1)//k).sum()),k),-1,np.int32)
        start=0;gi=0
        for length,count in zip(self.lengths.tolist(),sizes.tolist()):
            ng=(count+k-1)//k
            groups[gi:gi+ng].reshape(-1)[:count]=torch.randperm(length,generator=g,dtype=torch.int32).numpy()[:count]+start
            gi+=ng;start+=length
        return groups[torch.randperm(len(groups),generator=g,dtype=torch.int32).numpy()]
    def __iter__(self):
        cursor=self.start
        while cursor<self.stop:
            epoch,offset=divmod(cursor,self.n)
            packed=self.epoch_groups(epoch).reshape(-1)
            order=packed[packed>=0];end=min(self.n,offset+self.stop-cursor)
            for a in range(offset,end,65536):yield from order[a:min(a+65536,end)].tolist()
            cursor+=end-offset

def read_targets(path,targets,stats):
    """Seek to the last outstanding target's keyframe; collect all targets on that pass."""
    remaining=set(targets);images={}
    with av.open(str(path)) as container:
        stats['opens']+=1
        st=container.streams.video[0];st.codec_context.thread_count=1
        factor=st.time_base*30
        while remaining:
            end=max(remaining)
            # Same timestamp policy as the original reader, including the fallbacks
            # for streams that do not land on/before the requested presentation time.
            for lead in dict.fromkeys((0,30,end)):
                container.seek(max(0,round((end-lead)/30/float(st.time_base))),stream=st,backward=True,any_frame=False)
                stats['seeks']+=1
                for frame in container.decode(st):
                    stats['decoded']+=1
                    t=frame.pts*factor; idx=round(t)
                    if idx in remaining and abs(t-idx)<.5:
                        images[idx]=frame.to_image().convert('RGB').resize((256,256),Image.Resampling.BICUBIC)
                        remaining.remove(idx)
                    if t>=end-.5:break
                if end not in remaining:break
            else:raise ValueError(f'No matching frame {path} #{end}')
    return images

class GroupedFrames(HandsOnFrames):
    def __getitems__(self,indices):
        by_episode=defaultdict(list)
        for slot,idx in enumerate(indices):
            pos=bisect_right(self.ends,idx); off=int(self.ends[pos-1]) if pos else 0
            by_episode[pos].append((slot,int(idx),int(idx)-off))
        out=[None]*len(indices)
        stats=dict(opens=0,seeks=0,decoded=0)
        for pos,items in by_episode.items():
            r=self.rows[pos];targets={t for _,_,t in items}
            cameras=[read_targets(self.root/r['video_paths'][k],targets,stats) for k in CAMERAS]
            for slot,idx,t in items:
                out[slot]=self._sample(idx,r,t,lambda:[cam[t] for cam in cameras])
        worker=get_worker_info();directory=os.environ.get('HANDSON_PHOENIX_BATCH_REPORT_DIR')
        if directory and worker and worker.id==0 and not getattr(self,'_group_receipt',False):
            rank=int(os.environ['RANK']); path=Path(directory)/f'grouped-read-rank-{rank}.json'
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(rank=rank,indices=list(map(int,indices)),episodes=len(by_episode),
                                          requested_images=3*len(indices),**stats))+'\n')
            tmp.replace(path);self._group_receipt=True
        return out
