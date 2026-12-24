"""Read only selected Parquet rows; no videos, XYZ fitting or delta conversion."""
import json
from itertools import islice
from math import gcd
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info
from codebook.common import config

from codebook.bundles import bundle_of, domain_of, row_indices


def load_pack(entry, heldout_packages, validation=False):
    c = config(); path = Path(c['dataset_root'])/entry['labels']
    if not path.resolve().is_relative_to(Path(c['allowed_storage_root']).resolve()):
        raise ValueError('Unexpected data location')
    cols = ['source_package','sample_id','metadata_json','array__action',
            'array__state','array__action_mask','array__anchor_camera']
    table = pq.read_table(path, columns=cols)
    specs = json.loads(table.schema.metadata[b'video32.arrays'])
    indices = row_indices(entry)
    if 'row_mask' not in entry and len(table) != entry['length']:
        raise ValueError(f"Unmasked pack length differs from parquet: {path}")
    if len(set(indices)) != len(indices) or not indices or min(indices)<0 or max(indices)>=len(table):
        raise ValueError('Invalid selected rows')
    source = domain_of(bundle_of(entry)); rows=[]; dropped=0
    for row in table.take(indices).to_pylist():
        meta=json.loads(row['metadata_json'])
        if meta.get('action_delta_mode') != 'absolute': raise ValueError('Nonabsolute labels')
        package = row['source_package']
        if not package:
            raise ValueError(f"Missing source_package: {path}")
        # The same EgoScale recording can appear under different mount prefixes.
        key = Path(package).name if source == 'egoscale' else package
        if source == 'egoscale' and not validation and key in heldout_packages:
            dropped += 1
            continue
        def arr(k):
            s=specs[k];return np.frombuffer(row['array__'+k],dtype=s['dtype']).reshape(s['shape']).copy()
        action=arr('action').astype('float32');state=arr('state').astype('float32')
        mask=arr('action_mask').astype(bool);anchor=arr('anchor_camera').reshape(2,21,3).astype('float32')
        if action.shape!=(32,58) or state.shape!=(58,) or mask.shape!=(32,58):raise ValueError('Wrong Joint58 shape')
        # State condition depends exclusively on observation, never on future masks.
        if not np.isfinite(state).all() or not np.isfinite(anchor).all():raise ValueError('Invalid observed state')
        if not (np.ptp(anchor,axis=1).max(-1)>1e-5).all():raise ValueError('Degenerate observed skeleton')
        hm=mask.reshape(32,2,29).all(-1)
        if not np.isfinite(action[np.repeat(hm,29,-1)]).all():raise ValueError('Nonfinite valid action')
        if not hm.any(-1).all():dropped+=1;continue
        action=np.where(np.repeat(hm,29,-1),action,0)
        rows.append(dict(action=action,state=state,mask=hm,anchor_camera=anchor,
                         source=c['sources'].index(source),package=key,sample_id=row['sample_id']))
    return rows,dropped

class Stream(IterableDataset):
    def __init__(self,directory,rank=0,seed=0x1352952):
        self.directory=Path(directory);self.rank=rank;self.seed=seed
    def __iter__(self):
        c=config();selected=set(json.loads((self.directory/'heldout_packages.json').read_text()))
        worker = get_worker_info()
        seed = self.seed + 100003 * self.rank
        rng = np.random.default_rng(seed if worker is None else [seed, worker.id])
        offsets=np.memmap(self.directory/'train.offsets',dtype='int64',mode='r')
        queue=[];rejects=0
        with open(c['train_manifest'],'rb') as f:
            while True:
                if not queue:
                    f.seek(int(offsets[rng.integers(len(offsets))]));entry=json.loads(f.readline())
                    queue,dropped=load_pack(entry,selected)
                    rejects+=dropped
                    if rejects>10000 and not queue:raise RuntimeError('Too many invalid chunks')
                    rng.shuffle(queue)
                    if not queue:continue
                sample=queue.pop();sample['dropped_since_last']=rejects;rejects=0
                yield sample


class _TrainingBatchParts(IterableDataset):
    def __init__(self, stream, part_sizes):
        self.stream = stream
        self.part_sizes = part_sizes

    def __iter__(self):
        # Each worker reads Parquet serially. Workers already run in parallel.
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        size = self.part_sizes[get_worker_info().id % len(self.part_sizes)]
        samples = iter(self.stream)
        while True:
            rows = list(islice(samples, size))
            if not rows:
                yield {}
                continue
            yield {
                key: default_collate([row[key] for row in rows])
                for key in ('action', 'state', 'mask')
            }


def training_batches(stream, batch_size, num_workers, prefetch_batches):
    # PyTorch prefetches tasks per worker. Split each GPU batch into equal-work
    # parts so the total outstanding work is prefetch_batches complete batches.
    divisor = gcd(num_workers, prefetch_batches)
    parts_per_batch = num_workers // divisor
    base, extra = divmod(batch_size, parts_per_batch)
    part_sizes = [base + (i < extra) for i in range(parts_per_batch)]
    loader = DataLoader(
        _TrainingBatchParts(stream, part_sizes), batch_size=None,
        num_workers=num_workers, prefetch_factor=prefetch_batches // divisor,
        multiprocessing_context='forkserver',
    )
    parts = iter(loader)
    while True:
        group = [part for part in islice(parts, parts_per_batch) if part]
        yield {key: torch.cat([part[key] for part in group]) for key in group[0]}
