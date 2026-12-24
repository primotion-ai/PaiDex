"""Shared representation contract. Importing this module never touches CUDA."""
import os
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPRESENTATION = 'bimanual_wuji_joint58_relative_wrist_absolute_joint_B_v1'
ARCH = dict(codec_type="temporal_grouped_wrist_finger4_v1", normalization_version="stepwise_wrist_v1", action_dim=58, hidden_dim=1024, compression_ratio=4,
            max_robot_types=1, max_chunk_length=32,
            encoder=dict(num_heads=8, num_layers=12, dropout=.1),
            decoder=dict(num_heads=8, num_layers=4, dropout=.1),
            rvq=dict(codebook_size=2048, num_quantizers=4, use_kmeans_init=True,
                     use_ema_update=True, ema_decay=.99, threshold_ema_dead_code=2))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''): h.update(b)
    return h.hexdigest()

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)

@lru_cache(maxsize=1)
def config():
    return json.loads(Path(os.environ.get("CODEC_CONFIG", ROOT/"configs/stepwise.json")).read_text())

def normalization(path):
    from codebook.normalization import load_stats
    return load_stats(path)
