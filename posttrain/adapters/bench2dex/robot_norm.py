"""Full-window per-robot normalization. Keep the joint policy separate per task."""
import json
from pathlib import Path
import torch
from posttrain.adapters.bench2dex.base.src.anatomical import MAP_FILE
from posttrain.adapters.bench2dex.base.sft2b.deployment_codec import NativeCodec
from posttrain.adapters.bench2dex.base.tasks.joint_plan import verify_policy
from posttrain.adapters.bench2dex.base.sft2b.adapter import Collate
from posttrain.adapters.bench2dex.tail_transform import attach
from posttrain.adapters.bench2dex.settings import GRID, VISUAL
from posttrain.adapters.bench2dex.mt_data import (ROOT, SOURCE, JOBS, TASKS, ROBOTS, ROBOT, MixedData,
                     processor, pack, sha)

FILE=ROOT/'robot_full/normalization.json'
EXPECTED=json.loads((FILE.parent/'manifest.json').read_bytes())['normalization_sha256']

class Tables:
    def __init__(self,path=FILE):
        self.path=Path(path)
        if sha(self.path)!=EXPECTED:
            raise ValueError('Unexpected full-window normalization checksum')
        doc=json.loads(self.path.read_bytes())
        assert doc['episode_sha']==SOURCE['data']['sha256'] and doc['maps_sha']==sha(MAP_FILE)
        assert doc['group_by']=='robot' and sorted(doc['robots'])==ROBOTS
        assert doc['sampling']['fraction']==1 and doc['local_validation']==0
        assert doc['train_replays']==2600 and doc['train_frames']==1730320
        self.tasks=doc['task_metadata']
        assert sorted(self.tasks)==TASKS
        for t,m in self.tasks.items():
            j=JOBS[t]
            assert m['robot']==j['robot'] and m['task']==j['task'] and m['windows']==j['training_starts']
            assert t in doc['robots'][j['robot']]['tasks']
            verify_policy(j,m['joint_policy'])
        assert sorted(i for m in self.tasks.values() for i in m['indices'])==list(range(2600))

    def native(self,t):
        row=self.tasks[t]
        rob=row['robot']
        codec=NativeCodec(rob,self.path)
        attach(codec.codec)
        rule=row['joint_policy']
        active=codec.hand.mask.copy()
        axes={int(s):(int(i),int(k)) for s,i,k in zip(codec.hand.slot,codec.hand.idx,codec.hand.sign)}
        for x in rule['fixed']:
            slot=x['slot']
            assert axes[slot]==(x['native_index'],x['sign']) and active[slot]
            active[slot]=False
        assert active.tolist()==rule['active_mask']
        codec.codec.active_mask=active
        codec.codec.fixed=rule['fixed']
        codec.hand.mask=active.copy()
        return codec

class RobotData(MixedData):
    def __init__(self):
        super().__init__()
        tables=Tables()
        for t,ds in zip(TASKS,self.parts):
            robot=JOBS[t]['robot']
            codec=tables.native(t).codec
            assert [idx for idx,_ in ds.rows]==tables.tasks[t]['indices']
            assert codec.active_mask.tolist()==ds.active.tolist()
            assert ds.slots==[x['slot'] for x in codec.fixed]
            ds.norm_path=tables.path
            ds.codecs={robot:codec}
            ds.active=codec.active_mask

class RobotCollator:
    def __init__(self):
        self.encoder = Collate(processor(), supervise_subtask=False)
        self.encoder.processor.tokenizer.padding_side = "left"
        tasks=Tables().tasks
        masks=[]
        for t in TASKS:
            active=torch.tensor(tasks[t]['joint_policy']['active_mask'],dtype=torch.bool)
            masks.append(pack(active) if tasks[t]['robot']==ROBOT else active)
        self.masks=torch.stack(masks)

    def __call__(self, samples):
        inputs = dict(self.encoder.encode(samples, 'conditioned'))
        n = len(samples)
        assert inputs['image_grid_thw'].tolist() == [[1,GRID,GRID]] * (3*n)
        assert inputs['input_ids'].eq(self.encoder.processor.image_token_id).sum(1).eq(VISUAL).all()
        assert 'video_grid_thw' not in inputs and inputs['attention_mask'][:, -1].all()
        tasks = torch.tensor([s['task_index'] for s in samples])
        state = torch.stack([s['state'] for s in samples]).float()
        actions = torch.stack([s['action'] for s in samples])
        mask = torch.stack([s['action_mask'] for s in samples])
        assert torch.equal(mask[:,0], self.masks[tasks]) and not (mask & ~mask[:,:1]).any()
        assert not actions[~mask].any() and not state[~mask[:,0,:62]].any()
        assert torch.isfinite(state).all() and torch.isfinite(actions).all()
        inputs['current_state'] = state[:, None]
        return dict(inputs=inputs, actions=actions, mask=mask, tasks=tasks)

class RobotCodec:
    def __init__(self,t,checkpoint=None):
        tables=Tables(FILE if checkpoint is None else Path(checkpoint)/'normalization.json')
        self.native=tables.native(t)
        self.orca=JOBS[t]['robot']==ROBOT
        self.mask=torch.from_numpy(self.native.hand.mask.copy())
        if self.orca:self.mask=pack(self.mask)



    def state(self,qpos):
        x=self.native.state(qpos)
        return pack(torch.from_numpy(x)).numpy() if self.orca else x

    def actions(self,pred,qpos):
        return self.native.actions(unpack(pred) if self.orca else pred,qpos)


