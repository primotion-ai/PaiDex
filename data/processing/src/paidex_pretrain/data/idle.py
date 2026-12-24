"""Select active training windows using metric coordinates, without reading images."""
import argparse
import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def hand_excursions(anchor, future):
    """Maximum displacement from the current pose for EACH hand, in metres.

    Includes every future frame and all fingertips. One moving hand is sufficient
    to retain a window. Do not apply this criterion to normalized actions.
    """
    anchor = np.asarray(anchor, dtype=np.float64).reshape(-1, 2, 21, 3)
    future = np.asarray(future, dtype=np.float64).reshape(len(anchor), -1, 2, 21, 3)
    if future.shape[1] != 32 or not np.isfinite(anchor).all() or not np.isfinite(future).all():
        raise ValueError('Idle filtering requires finite current and 32-frame future hands')
    distances = np.linalg.norm(future - anchor[:, None], axis=-1)
    return distances.max(axis=(1, 3))


def active_windows(anchor, future, threshold_m=0.005):
    if not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('Idle threshold must be positive metres')
    return hand_excursions(anchor, future).max(axis=1) > threshold_m


def _init_worker():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _filter_shard(root, row, threshold):
    table = pq.read_table(Path(root) / row['shard'], columns=['action_path', 'state_index', 'action_indices'])
    indices = np.asarray(row['row_indices'], dtype=np.int32)
    selected = table.take(pa.array(indices)).to_pylist()
    paths = {r['action_path'] for r in selected}
    if len(paths) != 1 or len(indices) != row['length']:
        raise ValueError('Unexpected training shard layout')
    with np.load(Path(root) / paths.pop(), allow_pickle=False) as archive:
        raw = archive['actions'].reshape(-1, 2, 21, 3)
    excursions = []
    for start in range(0, len(selected), 256):
        batch = selected[start:start + 256]
        anchors = np.asarray([r['state_index'] for r in batch])
        targets = np.asarray([r['action_indices'] for r in batch])
        excursions.append(hand_excursions(raw[anchors], raw[targets]))
    movement = np.concatenate(excursions).max(axis=1)
    kept = indices[movement > threshold]
    result = {**row, 'row_indices': kept.tolist(), 'length': len(kept)}
    candidates = {str(t): int((movement <= t).sum()) for t in (0.001, 0.002, 0.005, 0.01)}
    return result, candidates


def validate_training_subset(previous, current):
    """Allow ONLY removed train rows; keep normalization and validation identical."""
    previous, current = Path(previous), Path(current)
    for name in ('normalization.json', 'val.jsonl', 'snapshot.json'):
        if (previous/name).read_bytes() != (current/name).read_bytes():
            raise ValueError(f'Training selection changed {name}')
    old = {r['shard']: r for r in map(json.loads, (previous/'train.jsonl').read_text().splitlines())}
    count = 0
    seen = set()
    for line in (current/'train.jsonl').read_text().splitlines():
        row = json.loads(line)
        shard = row['shard']
        if shard in seen or shard not in old:
            raise ValueError('Training subset contains duplicate or new shards')
        seen.add(shard)
        original = old[shard]
        if {k:v for k,v in row.items() if k not in ('length','row_indices')} != {k:v for k,v in original.items() if k not in ('length','row_indices')}:
            raise ValueError('Training subset changed shard metadata')
        indices = np.asarray(row['row_indices'], dtype=np.int64)
        if not len(indices) or len(indices) != row['length'] or np.any(np.diff(indices) <= 0) or not np.isin(indices, original['row_indices']).all():
            raise ValueError('Training subset contains unapproved rows')
        count += row['length']
    report = json.loads((current/'idle_report.json').read_text())
    original_count = sum(r['length'] for r in old.values())
    if count != report['active_train_windows'] or original_count != report['original_train_windows'] or count == 0:
        raise ValueError('Training subset counts disagree')
    return dict(original_train_windows=original_count, active_train_windows=count,
                excluded_idle_windows=original_count-count, normalization_unchanged=True,
                validation_unchanged=True)


def run_filter(manifest_dir, output, workers=16, threshold_m=0.005, limit=None):
    previous, output = Path(manifest_dir).resolve(), Path(output).resolve()
    if workers < 1 or not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('Invalid workers or idle threshold')
    if output == previous or output.exists():
        raise ValueError('Use a new derived directory; never overwrite a running manifest')
    stats = json.loads((previous/'normalization.json').read_text())
    root = stats['data_root']
    rows = [json.loads(l) for l in (previous/'train.jsonl').read_text().splitlines()]
    if limit is not None:
        rows = rows[:limit]
    output.mkdir(parents=True)
    results = {}; candidates = {str(t):0 for t in (0.001,0.002,0.005,0.01)}
    started = last = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'), initializer=_init_worker) as pool:
        iterator = iter(rows); pending = {}; exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2*workers:
                try:
                    row = next(iterator)
                except StopIteration:
                    exhausted = True; break
                pending[pool.submit(_filter_shard, root, row, threshold_m)] = row['shard']
            if not pending: break
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                key = pending.pop(future)
                result, counts = future.result()
                results[key] = result
                for threshold, count in counts.items(): candidates[threshold] += count
            if time.monotonic()-last >= 30:
                print(json.dumps({'status':'filtering','packages_done':len(results),'packages_total':len(rows),'elapsed_seconds':time.monotonic()-started}), flush=True)
                last = time.monotonic()
    temp = output/'train.jsonl.tmp'
    with temp.open('w') as handle:
        for row in rows:
            result = results[row['shard']]
            if result['length']: handle.write(json.dumps(result)+'\n')
    os.replace(temp,output/'train.jsonl')
    for name in ('normalization.json','val.jsonl','snapshot.json','validation.json','report.json'):
        (output/name).symlink_to(previous/name)
    original = sum(r['length'] for r in rows)
    kept = sum(r['length'] for r in results.values())
    report = dict(status='ready' if limit is None else 'probe_only', source_manifest=str(previous),
                  source_train_sha256=hashlib.sha256((previous/'train.jsonl').read_bytes()).hexdigest(),
                  threshold_m=threshold_m, criterion='max displacement of all 42 joints over current+32 native future frames; exclude only if BOTH hands below threshold',
                  original_train_windows=original, active_train_windows=kept, excluded_idle_windows=original-kept,
                  excluded_fraction=(original-kept)/original, candidate_threshold_counts=candidates,
                  preprocessing_labels_removed=False, validation_filtered=False, normalization_refitted=False,
                  elapsed_seconds=time.monotonic()-started)
    (output/'idle_report.json').write_text(json.dumps(report,indent=2))
    if limit is None:
        validation = validate_training_subset(previous,output)
        (output/'idle_validation.json').write_text(json.dumps(validation,indent=2))
    print(json.dumps(report),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-dir',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--threshold-m',type=float,default=0.005)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    run_filter(args.manifest_dir,args.output,args.workers,args.threshold_m,args.limit)


if __name__=='__main__': main()
