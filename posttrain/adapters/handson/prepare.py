"""Recreate the training manifest from the released training records."""
from pathlib import Path
import json, numpy as np, tarfile
from posttrain.adapters.handson.handson_ae.optical import world_T_optical

import os
root = Path(os.environ['HANDSON_DATA'])
out = Path(__file__).parent/'manifest'
out.mkdir(exist_ok=True)
rows = [json.loads(s) for s in (root/'source_manifest.jsonl').open()]
poses = np.broadcast_to(np.eye(4), (max(r['episode_index'] for r in rows)+1,4,4)).copy()
fields = 'episode_index episode_uid frames prompt split active_sides data_path video_paths'.split()
training = sorted([r for r in rows if r['split']=='train'],key=lambda x:x['episode_index'])
paths={Path(r['render_metadata_path']).name:r['episode_index'] for r in training}
if len(paths)!=len(training): raise ValueError('Repeated camera metadata')
archive=root/'provenance/render_metadata.tar'
if archive.is_file():
    with tarfile.open(archive,'r|*') as tar:
        for entry in tar:
            name=Path(entry.name).name
            if name in paths and entry.isfile():
                poses[paths.pop(name)]=world_T_optical(json.load(tar.extractfile(entry)))
for name,idx in paths.items():
    poses[idx]=world_T_optical(json.loads((root/'provenance/render_metadata'/name).read_text()))
with (out/'train.jsonl').open('w') as dest:
    for r in training:
        print(json.dumps(dict({k:r[k] for k in fields},task=r['source_task'])),file=dest)
np.save(out/'world_T_head_optical.npy',poses)
