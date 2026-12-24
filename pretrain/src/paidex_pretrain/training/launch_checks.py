"""Launch checks shared by the offline preflight and distributed fresh-run guard."""
import argparse
import json
import os
from pathlib import Path
import tempfile


def assert_fresh_run(log_dir, checkpoint_dir):
    # Launcher text logs/lock files may predate a successful start. Training
    # artifacts may not: mixing them would corrupt curves or overwrite weights.
    patterns = ('metrics.jsonl', 'checkpoint-*', 'resolved_config.yaml',
                'open_loop_validation_windows.json', 'training_precision.json',
                'optimizer_backend.json')
    for folder in dict.fromkeys((Path(log_dir), Path(checkpoint_dir))):
        for pattern in patterns:
            for item in folder.glob(pattern):
                raise RuntimeError(f'Existing training artifact: {item}. Choose fresh '
                                   'PAIDEX_OUTPUT.')


def check_fresh_run_collectively(accelerator, log_dir, checkpoint_dir):
    from accelerate.utils import broadcast_object_list
    status = [None]
    if accelerator.is_main_process:
        try:
            assert_fresh_run(log_dir, checkpoint_dir)
        except Exception as error:
            status[0] = f'{type(error).__name__}: {error}'
    # Every process receives the same decision before any can write training
    # artifacts. A slower node can no longer mistake this run for an old run.
    broadcast_object_list(status, from_process=0)
    if status[0] is not None:
        raise RuntimeError(status[0])


