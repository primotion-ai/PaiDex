"""Create a group-disjoint local split of the 26 primary task/robot pairs."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, re, os
import h5py, numpy as np, yaml
P=Path(__file__).resolve().parents[1]; M=P/'manifests'; DATA=Path(os.environ.get('BENCH2DEX_DATA','datasets/bench2dex'))
CAMS=('cam_stereo_left','cam_wrist_left','cam_wrist_right')
D=58; H=32
def txt(x):return x.decode() if isinstance(x,bytes) else str(x)
def write_json(p,obj):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)

def prepare():
    from posttrain.adapters.bench2dex.base.sft2b.stats import prep,O
    (O/'numeric').mkdir(exist_ok=True)
    names = json.loads((M/'normalization.json').read_text())
    for i,row in enumerate(json.loads((M/'episodes.json').read_text())):
        path=DATA/row['path']
        with path.open('rb') as src:
            if hashlib.file_digest(src,'sha256').hexdigest()!=row['sha256']:raise ValueError(path)
        with h5py.File(path,'r') as f:
            assert txt(f['meta/robot_key'][()])==row['robot']
            keys=[txt(s) for s in f['robot/joint_names'][:]]
            assert keys==[txt(s) for s in f['action/action_names'][:]]
            idx=[keys.index(s) for s in names[row['robot']]['names']]
            state=f['robot/qpos'][:][:,idx].astype('f')
            action=f['action/commanded'][:][:,idx].astype('f')
            good=f['frame_valid'][:].astype(bool)&f['action/action_valid'][:].astype(bool)
            good &= np.isfinite(state).all(1)&np.isfinite(action).all(1)
            home=f['meta/homing_start_sim_step'][()]
            if home>=0:good &= f['time/sim_step'][:]<home
            assert good.sum()==row['windows']
            out=M/row['numeric']
            out.parent.mkdir(exist_ok=True,parents=True)
            np.savez(out,state=state,action=action,valid=good,starts=np.flatnonzero(good).astype('i'))
            prep(i)

if __name__=='__main__':prepare()
