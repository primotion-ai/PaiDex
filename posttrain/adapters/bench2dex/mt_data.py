"""One model, one route per robot, one full-data statistics table per task."""
from pathlib import Path
import json
import numpy as np
import torch
import hashlib,h5py,os
from posttrain.adapters.bench2dex.base.sft2b.adapter import Frames
from posttrain.adapters.bench2dex.base.sft2b.stats import ROWS, CS
from posttrain.adapters.bench2dex.images import picture
from posttrain.adapters.bench2dex.base.tasks.history_spec import CAMS
from PIL import Image
from posttrain.adapters.bench2dex.base.src.dataset import instruction
from bisect import bisect_right
import io
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
from posttrain.adapters.bench2dex.base.tasks.orca58.slots import pack, unpack, ROBOT
from posttrain.adapters.bench2dex.base.sft2b.deployment_codec import NativeCodec

from posttrain.data.processor import build_processor

ROOT = Path(__file__).resolve().parent
OLD = ROOT/'base/tasks'
SOURCE = json.loads((OLD / 'plan.json').read_text())
JOBS = {x['task_ids'][0]:x for x in SOURCE['runs']}
TASKS = sorted(JOBS)
ROBOTS = sorted(set(x['robot'] for x in JOBS.values()))
ROUTES = [ROBOTS.index(JOBS[t]['robot']) for t in TASKS]
INIT = Path('weights/4b')
SEED = SOURCE['seed']
assert len(TASKS)==26 and len(ROBOTS)==12
assert len(set((x['robot'],x['embodiment']) for x in JOBS.values()))==12
SOURCE['data']={'sha256':sha(ROOT/'base/manifests/episodes.json')}

class TaskFrames(Frames):
    def __init__(self,job):
        self.rows=[(i,r) for i,r in enumerate(ROWS) if r['task']==job['task']]
        self.ends=np.cumsum([r['windows'] for _,r in self.rows])
        self.active=CS[job['robot']].mask.copy()
        self.slots=job['masked_slots']
        self.active[self.slots]=False

def processor():
    p = build_processor({'local_model_path':'models/Qwen3.5-4B'})
    # Append the current state immediately after the last real token for every row.
    p.tokenizer.padding_side = 'left'
    return p


class MixedData:
    def __init__(self):
        self.parts = [TaskFrames(JOBS[t]) for t in TASKS]
        self.sizes = [len(ds) for ds in self.parts]
        assert self.sizes == [JOBS[t]['norm_windows'] for t in TASKS]

    def __len__(self):
        return sum(self.sizes)

    def __getitem__(self, key):
        task, local = key
        ds = self.parts[task]
        # Reuse the numeric cache and the episode map only. Read no history.
        pos = bisect_right(ds.ends, local)
        i, r = ds.rows[pos]
        z = ds.nums(i)
        t = int(z['starts'][local - (int(ds.ends[pos-1]) if pos else 0)])
        raw = t + np.arange(32)
        ix = raw.clip(max=len(z['good'])-1)
        valid = np.logical_and.accumulate((raw == ix) & z['good'][ix])
        mask = valid[:,None] & ds.active
        codec = ds.codecs[r['robot']]
        s = z['s'][t]
        f = ds.file(r['path'])
        images = []
        for cam in CAMS:
            with Image.open(io.BytesIO(bytes(f['cameras/'+cam+'/rgb'][t]))) as im:
                images.append(picture(im))
        row = dict(images=images, state=torch.from_numpy(codec.state(s,ds.active)),
                   action=torch.from_numpy(codec.encode(z['a'][ix],s,mask)),
                   action_mask=torch.from_numpy(mask),subtask='',
                   instruction=instruction(r['robot'],f['meta/instruction'].asstr()[()].strip()))
        if ds.slots:
            row['action_mask'][:, ds.slots] = False
        if JOBS[TASKS[task]]['robot'] == ROBOT:
            for k in ('state','action','action_mask'):
                row[k] = pack(row[k])
        row['task_index'] = task
        return row


