#!/usr/bin/env python3
"""Run the standalone, detailed English RGB annotation pipeline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', help='JSONL of {video, output} or {manifest, output}')
    parser.add_argument('--config', default=str(HERE/'pipeline_config.json'))
    parser.add_argument('--endpoint')
    parser.add_argument('--model')
    for name in ['parallel-videos', 'window-workers', 'request-limit', 'decoder-threads']:
        parser.add_argument('--'+name, type=int)
    parser.add_argument('--cache-namespace', help='Use a new value when benchmarking to isolate server caches')
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved command and settings without running')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    for key in ['endpoint', 'model', 'parallel_videos', 'window_workers', 'request_limit', 'decoder_threads']:
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if min(config['rgb_width'], config['rgb_height'], config['local_max_tokens']) <= 0:
        parser.error('Image dimensions and local_max_tokens must be positive')
    env = os.environ.copy()
    overrides = dict(QWEN_RGB_WIDTH=str(config['rgb_width']), QWEN_RGB_HEIGHT=str(config['rgb_height']),
                     QWEN_LOCAL_MAX_TOKENS=str(config['local_max_tokens']), OMP_NUM_THREADS='1',
                     MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    env.update(overrides)
    command = [sys.executable, str(HERE/'batch.py'), str(Path(args.jobs).resolve()),
               '--direct', '--compact-overview', '--annotation-spec', 'rgb3_native_direct',
               '--prepare-mode', 'deferred', '--image-storage', 'memory', '--stream-input']
    for key in ['endpoint', 'model', 'parallel_videos', 'window_workers', 'request_limit', 'pool_fps',
                'base_fps', 'window', 'context', 'max_images', 'max_pixels', 'decoder_threads',
                'render_workers', 'decode_pass', 'raw_cache_mib', 'prefetch_windows', 'overview_context']:
        command.extend(['--'+key.replace('_', '-'), str(config[key])])
    if args.cache_namespace:
        command.extend(['--cache-namespace', args.cache_namespace])
    if args.dry_run:
        print(json.dumps(dict(command=command, environment=overrides, config=config), indent=2))
        return
    jobs = [json.loads(line) for line in Path(args.jobs).read_text().splitlines() if line.strip()]
    if not jobs:
        parser.error('The job list is empty')
    if any('output' not in job or (('video' in job) == ('manifest' in job)) for job in jobs):
        parser.error('Each job needs output and exactly one of video or manifest')
    for job in jobs:
        source = Path(job.get('video', job.get('manifest')))
        if not source.is_file():
            parser.error(f'Missing input: {source}')
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == '__main__':
    main()
