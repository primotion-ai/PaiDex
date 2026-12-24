import json,sys
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
import numpy as np
import torch
import pyarrow.parquet as pq
import av
from PIL import Image
from .optical import transform58
from .encoding import REP,encode,Affine
from .cameras import contract,CAMERAS

def read_image(path, idx):
    with av.open(str(path)) as c:
        st=c.streams.video[0];st.codec_context.thread_count=1
        for lead in dict.fromkeys((0,30,idx)):
            c.seek(max(0,round((idx-lead)/30/float(st.time_base))),stream=st,backward=True,any_frame=False)
            for fr in c.decode(st):
                t=fr.pts*st.time_base*30
                if abs(t-idx)<.5:
                    return fr.to_image().convert('RGB').resize((256,256),Image.Resampling.BICUBIC)
                if t>idx+.5:break
    raise ValueError(f'No matching frame {path} #{idx}')

class HandsOnFrames:
    def __init__(self,manifest,normalization,action_dim,representation,camera_config):
        self.root=Path(camera_config['data_root']);assert representation==REP and action_dim==58
        self.camera_keys,self.image_size=contract(camera_config)
        self.poses=np.load(camera_config['world_T_head_optical'])
        self.rows=[json.loads(l) for l in Path(manifest).open()]
        for row in self.rows:row['windows']=row['frames']
        self.ends=np.cumsum([r['frames'] for r in self.rows])
        stats=json.loads(Path(normalization).read_text())
        from posttrain.data.wrist_stepwise import StepwiseWristNormalizer
        self.act,self.st=[StepwiseWristNormalizer(stats,k) for k in ('action','state')]
        sys.path.insert(0,str(self.root/'code'))
        from prompt_sampler import PromptSampler
        self.prompts=PromptSampler(self.root/'language/prompt_paraphrases.json',seed=42)
    def __len__(self):return int(self.ends[-1])
    @lru_cache(12)
    def numeric(self,p):
        t=pq.read_table(self.root/p,columns=['frame_index','observation.state','action'],use_threads=False)
        assert np.array_equal(t['frame_index'].to_numpy(),np.arange(len(t)))
        def array(key):
            v=t[key].combine_chunks()
            return np.asarray(v.flatten().to_numpy(zero_copy_only=False),dtype='f').reshape(len(t),52)
        idx=int(Path(p).stem.split('_')[-1]);T=np.linalg.inv(self.poses[idx])
        return transform58(encode(array('observation.state')),T), transform58(encode(array('action')),T)
    def __getitem__(self,idx):
        pos=bisect_right(self.ends,idx);r=self.rows[pos];i=int(idx-(self.ends[pos-1] if pos else 0))
        return self._sample(idx, r, i, lambda: [read_image(self.root/r['video_paths'][k],i) for k in CAMERAS])
    def _sample(self,idx,r,i,images):
        st,action=self.numeric(r['data_path'])
        assert len(action)==r['frames']
        ids=i+np.arange(32);mask=ids<len(action)
        assert set(r['active_sides']) and set(r['active_sides'])<= {'left','right'}
        # Supervise both recorded hands, including the stationary hand in single-hand demonstrations.
        valid=np.broadcast_to(mask[:,None],(32,58)).copy()
        a=self.act.encode(action[ids.clip(max=len(action)-1)],valid,anchor=st[i])
        prompt=self.prompts.sample(r['task'],r['prompt'],r['episode_uid'],i,split='train' if r['split']=='train' else 'canonical')['prompt']
        return dict(window_index=int(idx),state=torch.from_numpy(self.st.encode(st[i])),action=torch.from_numpy(a),
            action_mask=torch.from_numpy(valid),instruction=prompt,subtask='',
            images=images(),episode=r['episode_index'],frame_index=i)
    def close(self):self.numeric.cache_clear()
