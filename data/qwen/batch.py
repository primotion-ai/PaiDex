"""Run a JSONL of {manifest, output} jobs with bounded parallel videos/windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from threading import BoundedSemaphore
import time

from pipeline import parser, run, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jobs', help='JSONL with absolute manifest and output paths')
    p.add_argument('--parallel-videos', type=int, default=1)
    p.add_argument('--window-workers', type=int, default=4)
    p.add_argument('--endpoint', default='http://127.0.0.1:18112/v1')
    p.add_argument('--model', default='Qwen3.8-27B')
    p.add_argument('--annotation-spec', choices=['rgb3_native_direct'], default='rgb3_native_direct')
    p.add_argument('--direct', action='store_true', help='Skip all model review and repair stages')
    p.add_argument('--request-limit', type=int, help='Shared HTTP request limit across all videos')
    p.add_argument('--prepare-mode', choices=['eager','deferred'], help='Raw-video jobs: direct defaults to deferred, otherwise eager')
    p.add_argument('--pool-fps', type=float, default=8)
    p.add_argument('--hand-crop-mode', choices=['legacy'], default='legacy',
                   help='Crop recipe for raw-video jobs; prepared manifests retain their recipe')
    p.add_argument('--image-storage', choices=['disk','memory'], default='disk')
    p.add_argument('--render-workers', type=int, default=1)
    p.add_argument('--decoder-threads', type=int, default=4)
    p.add_argument('--decode-pass', choices=['two','single'], default='two')
    p.add_argument('--raw-cache-mib', type=float, default=2048)
    p.add_argument('--stream-input', action='store_true')
    p.add_argument('--prefetch-windows', type=int, default=1)
    p.add_argument('--window', type=float, default=8)
    p.add_argument('--context', type=float, default=.5)
    p.add_argument('--base-fps', type=float, default=1)
    p.add_argument('--max-images', type=int, default=20)
    p.add_argument('--max-pixels', type=int, default=2097152)
    p.add_argument('--cache-namespace', help='Optional vLLM cache namespace shared within this batch')
    p.add_argument('--compact-overview',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--overview-context', choices=['full','scene'], default='full')
    args = p.parse_args()
    if not args.direct:p.error('Review is disabled; use --direct')
    if args.overview_context == 'scene' and not args.direct:
        p.error('Scene-only overview context requires --direct')
    if args.parallel_videos < 1 or args.window_workers < 1:
        p.error('Concurrency must be positive')
    if args.request_limit is not None and args.request_limit < 1:
        p.error('Request limit must be positive')
    if min(args.pool_fps,args.window,args.context,args.base_fps,args.raw_cache_mib) <= 0 or args.decoder_threads < 0 or args.prefetch_windows < 0 or args.max_images < 2:
        p.error('Invalid input preparation/sampling settings')
    jobs = [json.loads(line) for line in Path(args.jobs).read_text().splitlines() if line.strip()]
    if any(j.get('lerobot_root') or j.get('data') for j in jobs):p.error('RGB-only jobs must not supply physical data')
    outputs = [str(Path(j['output']).resolve()) for j in jobs]
    if len(outputs) != len(set(outputs)):
        p.error('Output directories must be unique across jobs')
    for item in jobs:
        if ('manifest' in item) == ('video' in item):
            p.error('Each job must specify exactly one of manifest or video')
    prepare_mode=args.prepare_mode or ('deferred' if args.direct else 'eager')
    if args.stream_input and (not args.direct or args.image_storage!='memory'):
        p.error('Streaming requires --direct --image-storage memory')
    if args.compact_overview and not args.direct:
        p.error('Compact overview requires --direct')
    if prepare_mode=='deferred' and not args.direct and any('video' in j for j in jobs):
        p.error('Deferred raw preparation requires --direct')
    gate=BoundedSemaphore(args.request_limit) if args.request_limit else None
    started=time.perf_counter()

    def job(item):
        tick=time.perf_counter()
        try:
            if 'video' in item:
                output=Path(item['output']).resolve()
                output.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,str(Path(__file__).with_name('prepare.py')),
                    '--video',item['video'],'--output',str(output/'input'),
                    '--fps',str(args.pool_fps),'--decoder-threads',str(args.decoder_threads)]
                command += ['--hand-crop-mode', args.hand_crop_mode]
                if prepare_mode=='deferred':
                    command+=['--deferred']
                for key in ('lerobot_root','data'):
                    if item.get(key):
                        command+=['--'+key.replace('_','-'),item[key]]
                with (output/'prepare.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
                manifest=str(output/'input/manifest.json')
            else:
                manifest=item['manifest']
            prepared=time.perf_counter()-tick
            cli=['--manifest',manifest,'--output',item['output'],
                '--workers',str(args.window_workers),'--endpoint',args.endpoint,'--model',args.model]
            for key in ('image_storage','decoder_threads','decode_pass','raw_cache_mib',
                        'render_workers','annotation_spec','prefetch_windows','window','context','base_fps','max_images','max_pixels','overview_context'):
                cli+=['--'+key.replace('_','-'),str(getattr(args,key))]
            if args.cache_namespace:
                cli+=['--cache-namespace',args.cache_namespace]
            if args.direct:
                cli+=['--direct']
            if args.stream_input:
                cli+=['--stream-input']
            if args.compact_overview:
                cli+=['--compact-overview']
            config=parser().parse_args(cli)
            run(config,request_gate=gate)
            return {'manifest':manifest,'output':item['output'],'status':'completed',
                'seconds':time.perf_counter()-tick,'initial_prepare_seconds':prepared,
                'input_mode':'raw_video' if 'video' in item else 'existing_manifest'}
        except Exception as exc:
            failure = {'manifest':item.get('manifest'),'video':item.get('video'),
                'output':item['output'],'status':'failed','error':str(exc)}
            write(Path(item['output'])/'failure.json', failure)
            return failure

    with ThreadPoolExecutor(max_workers=args.parallel_videos) as pool:
        result = list(pool.map(job, jobs))
    write(Path(args.jobs).with_suffix('.results.json'), result)
    write(Path(args.jobs).with_suffix('.batch.json'),dict(settings=vars(args),
        seconds=time.perf_counter()-started,completed=sum(r['status']=='completed' for r in result),
        failed=sum(r['status']=='failed' for r in result),
        timing_scope='Raw-video jobs: includes preparation through annotation export. Manifest jobs: excludes prior input preparation. Individual seconds include shared-request queue waiting.'))
    if any(r['status'] == 'failed' for r in result):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
