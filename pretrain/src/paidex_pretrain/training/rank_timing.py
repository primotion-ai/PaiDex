"""Opt-in local stage events; no collectives or CUDA calls in the recorder."""
import json
import os
import socket
import time
from pathlib import Path

class RankTiming:
    def __init__(self, rank):
        directory = os.environ.get('PAIDEX_RANK_TIMING_DIR')
        self.enabled = bool(directory)
        self.handle = None
        self.rank = rank
        self.step = 0
        self.batch_index = -1
        if self.enabled:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            self.handle = (path / f'rank-{rank:03d}-pid-{os.getpid()}.jsonl').open('x', buffering=1)
            self.mark('init', host=socket.gethostname(), pid=os.getpid())

    def mark(self, stage, **extra):
        if self.step > 100:
            self.close()
        if self.handle is not None:
            self.handle.write(json.dumps(dict(time_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), rank=self.rank, step=self.step, batch_index=self.batch_index, stage=stage, **extra)) + '\n')

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        self.enabled = False
