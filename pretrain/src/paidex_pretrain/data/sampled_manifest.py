"""Validate a published sampled index once, then reuse an atomic manifest receipt.

The index is immutable and mmap-backed. No per-sample Python index or permutation
is rebuilt on startup. A source fingerprint change fails closed.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

INDEX_DTYPE = np.dtype([('pid', '<u8'), ('overlay', '<u4'), ('keep', '<u4'), ('end', '<u4')])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return dict(path=str(p), size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def verify_saved_manifest(directory):
    directory = Path(directory)
    receipt = json.loads((directory / 'INITIALIZED.json').read_text())
    if receipt.get('schema') != 'paidex_sampled_manifest_v1' or not receipt.get('complete'):
        raise ValueError('Incomplete sampled manifest initialization')
    for item in receipt['sources'].values():
        if fingerprint(item['path']) != item:
            raise ValueError(f"Manifest source changed: {item['path']}; prepare a new manifest directory")
    for name, digest in receipt['saved_sha256'].items():
        if sha256(directory / name) != digest:
            raise ValueError(f'Saved manifest changed: {name}')
    if (directory / 'packs.npy').resolve() != Path(receipt['sources']['index']['path']):
        raise ValueError('Saved index points to a different source')
    return receipt


def validate_index(path, descriptor):
    ix = np.load(path, mmap_mode='r', allow_pickle=False)
    if ix.ndim != 1 or ix.dtype != INDEX_DTYPE or len(ix) != descriptor['packs']:
        raise ValueError('Sample index shape/dtype mismatch')
    # Validate all rows in bounded-memory chunks. Original overlay masks remain
    # distinct from sampling masks, so text keeps its original annotation row.
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    previous = 0
    for start in range(0, len(ix), 1_000_000):
        rows = ix[start:start + 1_000_000]
        keep = np.ascontiguousarray(rows['keep'])
        if np.any(keep == 0):
            raise ValueError('Empty sampling mask')
        counts = lut[keep.view(np.uint8).reshape(-1, 4)].sum(axis=1, dtype=np.uint64)
        expected = previous + np.cumsum(counts, dtype=np.uint64)
        if not np.array_equal(expected, rows['end']):
            raise ValueError('Sample cumulative ends disagree with selected rows')
        original = rows['overlay']
        if np.any((original != 0) & ((keep & ~original) != 0)):
            raise ValueError('Sampling mask selects a row outside original label mask')
        previous = int(expected[-1])
    if previous != descriptor['samples'] or previous % 32:
        raise ValueError('Sample count must match descriptor and complete local batches')
    return dict(packs=len(ix), samples=previous, local_batch_size=32)


def prepare_manifest(dataset_root, destination, normalization, data_config):
    source = Path(dataset_root) / 'sampled'
    if not source.is_dir():source=Path(dataset_root)/'manifests'
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs = dict(train=source / 'train.jsonl', index=source / 'packs.npy',
                  val=source / 'val.jsonl', ready=source / 'ready.json',
                  normalization=Path(normalization), data_config=Path(data_config))
    with (destination.parent / (destination.name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = {k: fingerprint(p) for k, p in inputs.items()}
        if destination.exists():
            receipt = verify_saved_manifest(destination)
            if receipt['sources'] != sources:
                raise ValueError('Initialization inputs changed; use a new manifest destination')
            return dict(status='reused', samples=receipt['samples'], packs=receipt['packs'])
        started = time.monotonic()
        descriptor = json.loads(inputs['train'].read_text())
        ready = json.loads(inputs['ready'].read_text())
        if descriptor.get('format') != 'video32_sampled_48x32_v1' or descriptor.get('index') != 'packs.npy':
            raise ValueError('Unsupported sampled manifest')
        if not ready.get('complete') or ready.get('status') != 'validated':
            raise ValueError('Dataset release is not validated')
        if sha256(inputs['train']) != ready['manifest_sha256']['train']:
            raise ValueError('Descriptor digest differs from release')
        if sha256(inputs['index']) != descriptor['sha256'] or descriptor['sha256'] != ready['manifest_sha256']['index']:
            raise ValueError('Binary index digest differs from release')
        if sha256(inputs['val']) != ready['manifest_sha256']['val']:
            raise ValueError('Validation manifest differs from release')
        counts = validate_index(inputs['index'], descriptor)
        if counts['samples'] != ready['totals']['train']:
            raise ValueError('Sample count differs from release')
        if sources != {k: fingerprint(p) for k, p in inputs.items()}:
            raise ValueError('Inputs changed during initialization')
        stage = Path(tempfile.mkdtemp(prefix=destination.name + '.building-', dir=destination.parent))
        try:
            for key, name in [('train', 'train.jsonl'), ('val', 'val.jsonl'), ('normalization', 'normalization.json')]:
                shutil.copyfile(inputs[key], stage / name)
            (stage / 'packs.npy').symlink_to(inputs['index'].resolve())
            receipt = dict(schema='paidex_sampled_manifest_v1', complete=True,
                           sources=sources, **counts, index_sha256=descriptor['sha256'],
                           saved_sha256={n: sha256(stage / n) for n in ['train.jsonl', 'val.jsonl', 'normalization.json']},
                           initialized_unix=time.time(), initialization_seconds=time.monotonic() - started)
            (stage / 'INITIALIZED.json').write_text(json.dumps(receipt, indent=2) + '\n')
            for p in stage.iterdir():
                if not p.is_symlink():
                    with p.open('rb') as f:
                        os.fsync(f.fileno())
            stage.rename(destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return dict(status='initialized', **counts, seconds=receipt['initialization_seconds'])
