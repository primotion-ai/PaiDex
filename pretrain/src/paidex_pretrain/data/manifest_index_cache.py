"""Immutable manifest indexes shared by ranks and reopened by spawned workers."""
import hashlib
import json
from pathlib import Path
import numpy as np


def identity(manifest, config):
    p = Path(manifest).resolve()
    st = p.stat()
    return {'schema': 1, 'manifest': str(p), 'size': st.st_size,
            'mtime_ns': st.st_mtime_ns,
            'sha256': config['source_train_manifest_sha256'],
            'bundles': config.get('video32_bundles', []),
            'source_offsets': config.get('video32_source_pack_id_offsets', {}),
            'aligned_overlay': bool(config.get('video32_aligned_stream_overlay'))}


def cache_path(manifest, config):
    key = hashlib.sha256(json.dumps(identity(manifest, config), sort_keys=True).encode()).hexdigest()
    return Path(config['video32_manifest_index_cache']) / key


class MappedRowMasks:
    def __init__(self, folder):
        self.ids = np.load(Path(folder) / 'mask_ids.npy', mmap_mode='r', allow_pickle=False)
        self.values = np.load(Path(folder) / 'mask_values.npy', mmap_mode='r', allow_pickle=False)
    def get(self, pid, default=None):
        i = int(np.searchsorted(self.ids, pid))
        return int(self.values[i]) if i < len(self.ids) and self.ids[i] == pid else default


def attach(dataset, folder):
    folder = Path(folder)
    receipt = json.loads((folder / 'READY.json').read_text())
    if receipt['identity'] != identity(dataset.manifest, dataset.config):
        raise ValueError('Manifest index cache identity mismatch; rebuild cache')
    dataset.pack_ids = np.load(folder / 'pack_ids.npy', mmap_mode='r', allow_pickle=False)
    dataset.ends = np.load(folder / 'ends.npy', mmap_mode='r', allow_pickle=False)
    if (dataset.pack_ids.dtype != np.int64 or dataset.ends.dtype != np.int64
            or dataset.pack_ids.shape != (receipt['packs'],)
            or dataset.ends.shape != dataset.pack_ids.shape
            or int(dataset.ends[-1]) != receipt['samples']):
        raise ValueError('Invalid manifest index cache arrays')
    dataset.row_masks = MappedRowMasks(folder)
    dataset._manifest_index_cache = str(folder)
