"""Convert accepted source windows to training packs and caption clocks."""
import argparse,io,json
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from paidex_pretrain.data.video32_dataset_release import write_pack
from paidex_pretrain.data.joint58_frame import encode_absolute_B,encode_absolute_joint58,ABSOLUTE_REPRESENTATION
from paidex_pretrain.data.fused_left_camera_dataset import task_condition
from paidex_pretrain.data.head_motion import read_native_head,row_condition

def convert(folder,bundle,root,key,offset=0):
    meta=json.loads((folder/'package_metadata.json').read_text())
    if not meta.get('custom_annotation'):meta['custom_annotation']={}
    native=read_native_head(meta['source_package'])
    rows=pq.read_table(folder/'samples.parquet').to_pylist()
    directory=root/'bundles'/bundle
    with np.load(folder/'gt.npz') as z,(folder/'images.tar').open('rb') as images:
        hands,targets,poses=[z[k] for k in ('state_left_camera','gt_left_camera','camera_pose_world')]
        for i in range(0,len(rows),32):
            samples,origins,clocks=[],[],[]
            pid=offset+i//32
            for slot,row in enumerate(rows[i:i+32]):
                j=row['gt_row']
                frames=np.asarray(row['action_source_rows'],dtype=np.int64)
                if not np.array_equal(frames,row['observation_row']+np.arange(1,33)):raise ValueError(j)
                state=hands[j].astype(float)
                absolute=encode_absolute_B(state,targets[j].astype(float))
                action,anchor,extra=encode_absolute_joint58(state,absolute)
                head=row_condition(row,native,{},poses[j])
                images.seek(row['image_offset'])
                rgb=Image.open(io.BytesIO(images.read(row['image_length']))).convert('RGB')
                name,details,prompt=task_condition(meta,row)
                times=np.asarray(row['action_timestamps'],dtype=float)
                samples.append(dict(instruction=prompt,task_name=name,task_details=details,
                    subtask=row.get('subtask'),images=[rgb],state=anchor,action=action,
                    action_mask=np.ones((32,58),bool),package=key,timestamp=row['timestamp'],
                    archive_row=j,observation_row=row['observation_row'],action_source_rows=frames,
                    action_timestamps=times,representation=ABSOLUTE_REPRESENTATION,
                    action_delta_mode='absolute',label_source='stored_B',**head,**extra))
                origins.append(dict(sample_id=f'{key}/{j}',gt_path=str(folder/'gt.npz'),archive_row=j))
                clocks.append(dict(source_key=key,pack_id=pid,frame_id=slot,frames=len(native[0]),
                    observation_row=row['observation_row'],timestamp=row['timestamp'],
                    action_source_rows=frames.tolist(),action_timestamps=times.tolist(),subtask=row.get('subtask')))
            receipt=write_pack(directory,pid,samples,origins)
            for k in ('labels','video'):receipt[k]=str(Path('bundles')/bundle/receipt[k])
            yield receipt,clocks

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packages',type=Path,help='JSONL containing folder and source_key')
    p.add_argument('root',type=Path)
    a=p.parse_args()
    (a.root/'manifests').mkdir(parents=True,exist_ok=True)
    with (a.root/'manifests/train.jsonl').open('x') as out,(a.root/'chunks.jsonl').open('x') as clocks:
        import yaml
        layout=yaml.safe_load((Path(__file__).resolve().parents[1]/'pretrain/4b/config/data.yaml').read_text())
        offsets={b['name']:b['pack_id_offset'] for b in layout['video32_bundles']}
        local_ids=dict.fromkeys(offsets,0)
        last=-1
        for row in map(json.loads,a.packages.open()):
            name=row.get('bundle','previous')
            offset=offsets[name]
            if offset<last:raise ValueError('Order packages by video32_bundles')
            last=offset
            for record,items in convert(Path(row['folder']),name,a.root,row['source_key'],local_ids[name]):
                record['pack_id']+=offset
                for clock in items:
                    clock['pack_id']+=offset
                    if 'video' in row:clock['video']=row['video']
                    if 'origin_frame' in row:clock['origin_frame']=row['origin_frame']
                print(json.dumps(record),file=out)
                for x in items:print(json.dumps(x),file=clocks)
                local_ids[name]+=1
