import os
"""Detailed English direct annotation from timestamped RGB frames."""
import argparse
import base64
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import re
from pathlib import Path
from threading import Lock
import time

import jsonschema
import requests

from prompts import ROLE, OVERVIEW, DRAFT


def obj(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


TEXT = {'type': 'string','pattern':r'^[^0-9]+$'}
NUM = {'type': 'number'}
CATEGORIES = ['hand_identity', 'visibility', 'contact', 'object_identity',
              'transition', 'boundary', 'detail', 'scene']
VERDICT = {'type': 'string', 'enum': ['supported', 'contradicted', 'uncertain',
                                    'appropriate_uncertainty', 'not_applicable']}
FAIL_VERDICTS = {'contradicted', 'uncertain'}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def validate_manifest(manifest, check_images=True):
    duration = manifest['duration']
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid duration')
    times = [f['time'] for f in manifest['frames']]
    if not times or any(not math.isfinite(t) or t < 0 or t >= duration for t in times):
        raise ValueError('Invalid source timestamps')
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Source times must be strictly increasing')
    ids = [f['frame_index'] for f in manifest['frames']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate frame identifiers')
    if times[0] > .1:
        raise ValueError('Manifest must include the beginning of the video')
    for f in manifest['frames']:
        if check_images and not Path(f['path']).is_file():
            raise ValueError(f"Missing image: {f['path']}")


def sample(frames, start, end, fps, limit, anchors=()):
    available = [f for f in frames if start <= f['time'] <= end]
    if not available:
        raise ValueError('No frames in requested interval')
    times = [f['time'] for f in available]
    by_id = {f['frame_index']: f for f in available}
    mandatory = {available[0]['frame_index'], available[-1]['frame_index']}
    for f in anchors:
        if f['frame_index'] not in by_id:
            raise ValueError('An evidence anchor lies outside the available source interval')
        mandatory.add(f['frame_index'])
    if len(mandatory) > limit:
        raise ValueError('Image budget cannot preserve all evidence anchors')
    # Select nearest source frames on a fixed clock, rather than repeatedly adding a
    # rounded source-frame interval (which drifts at rates such as 30 -> 4 FPS).
    candidates = set(mandatory)
    ticks = int((times[-1]-times[0])*fps+1e-6)+1
    if ticks >= len(available):
        candidates.update(by_id)
    else:
        for i in range(ticks):
            t = times[0]+i/fps
            k = bisect_left(times, t)
            choices = [j for j in [k-1, k] if 0 <= j < len(times)]
            j = min(choices, key=lambda j: (abs(times[j]-t), j))
            candidates.add(available[j]['frame_index'])
    optional = sorted((by_id[i] for i in candidates-mandatory), key=lambda f: f['time'])
    budget = limit-len(mandatory)
    if len(optional) > budget:
        optional = [optional[round((i+.5)*len(optional)/budget-.5)] for i in range(budget)] if budget else []
    picked = [by_id[i] for i in mandatory]+optional
    return sorted(picked, key=lambda f: f['time'])


def windows(duration, coarse, max_window):
    # Coarse boundaries plan the work; they are not final action boundaries.
    points = sorted(set([0., duration] + [float(e[k]) for e in coarse
        for k in ('start_time', 'end_time') if 0 < float(e[k]) < duration]))
    # Avoid meaningless tiny windows from noisy coarse boundaries.
    kept = [0.]
    for p in points[1:-1]:
        if p-kept[-1] >= .5 and duration-p >= .5:
            kept.append(p)
    kept.append(duration)
    result = []
    for a, b in zip(kept, kept[1:]):
        n = math.ceil((b-a)/max_window)
        result += [(round(a+(b-a)*i/n, 6), round(a+(b-a)*(i+1)/n, 6)) for i in range(n)]
    return result


def draft_schema(frames, start, end, rich=False):
    bounds = sorted(set([start, end]+[f['time'] for f in frames if start < f['time'] < end]))
    event = obj({
        'start_time': {'type': 'number', 'enum': bounds[:-1]},
        'end_time': {'type': 'number', 'enum': bounds[1:]},
        **({key: TEXT for key in ('scene','left_hand','right_hand')} if rich else {'left': TEXT, 'right': TEXT, 'change': TEXT})})
    first = json.loads(json.dumps(event))
    first['properties']['start_time'] = {'type': 'number', 'enum': [start]}
    # Explicit first item prevents the model from omitting the initial stationary/occluded interval.
    return obj({'first': first, 'remaining': {'type': 'array', 'items': event}})


def direct_events(raw, start, end):
    """Only discard empty intervals at an existing boundary. Never fill gaps."""
    cursor = round(start * 1e6)
    stop = round(end * 1e6)
    events = []
    for event in [raw['first'], *raw['remaining']]:
        a, b = (round(event[key] * 1e6) for key in ('start_time', 'end_time'))
        if a != cursor or not a <= b <= stop:
            raise ValueError(f'Non-contiguous timeline at {cursor} us')
        if a == b:
            continue
        events.append(event)
        cursor = b
    if not events or cursor != stop:
        raise ValueError('Incomplete timeline')
    return events


def validate_draft(draft, start, end, measured_head=False):
    cursor = start
    for e in draft['subtasks']:
        a, b = e['start_time'], e['end_time']
        if not all(math.isfinite(t) for t in (a, b)) or abs(a-cursor) > 1e-5 or not a < b <= end+1e-5:
            raise ValueError(f'Non-contiguous timeline: expected {cursor}, got {a},{b}')
        if 'left_hand' not in e['left'] or 'right_hand' not in e['right']:
            raise ValueError('Each hand needs an explicit anatomical identity')
        if measured_head and re.search(r'viewpoint|raise the head|lower the head|turn the head|head movement',
                                      e['left']+e['right']+e['change']):
            raise ValueError('Head/camera direction must come from measured poses, not model-authored prose')
        cursor = b
    if abs(cursor-end) > 1e-5:
        raise ValueError('Incomplete timeline')


class Client:
    def __init__(self, args, output):
        self.args, self.output = args, output
        self.counts = {'cache_hits': 0, 'fresh_calls': 0}
        self.lock = Lock()

    def call(self, stage, prompt, frames, schema, tokens=2200):
        gate = getattr(self, 'request_gate', None)
        if gate is None:
            return self._call(stage, prompt, frames, schema, tokens)
        queued = time.perf_counter()
        with gate:
            queue_seconds = time.perf_counter()-queued
            return self._call(stage, prompt, frames, schema, tokens, queue_seconds)

    def _call(self, stage, prompt, frames, schema, tokens=2200, queue_seconds=0.):
        content = [{'type': 'text', 'text': prompt}]
        attachments = []
        provider = getattr(self, 'image_provider', None)
        for f in frames:
            data = provider.get_jpeg(f) if provider else Path(f['path']).read_bytes()
            content += [{'type': 'text', 'text': f"Source frame ID={f['frame_index']}, absolute time={f['time']:.6f} seconds."},
                        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' +
                         base64.b64encode(data).decode()}}]
            attachments.append(dict(**{k:f[k] for k in ('frame_index','time','path')},
                image_sha256=hashlib.sha256(data).hexdigest(),
                storage=provider.storage if provider else 'disk'))
        role = ROLE
        crop_mode = getattr(self, 'hand_crop_mode', None) or getattr(provider, 'config', {}).get('hand_crop_mode')
        if crop_mode == 'dual_context_v2':
            role += ('\nDual-scale collage: the top is the full scene; the first row shows hand details, and the second row shows wider tool/contact context from the same frame.'
                     'The four local views repeat the same two hands and objects; they do not add objects.'
                     'Crop labels identify the anatomical hand at the center, not the holder of every object in the crop. The other hand may also appear.'
                     'Infer grasp, contact, and actions from the actual full-scene and local RGB views. Context crops are not grasp or contact measurements.')
        body = {'model': self.args.model, 'temperature': 0, 'max_tokens': tokens,
                'messages': [{'role': 'system', 'content': role}, {'role': 'user', 'content': content}],
                'chat_template_kwargs': {'enable_thinking': False},
                'mm_processor_kwargs': {'size': {'longest_edge': self.args.max_pixels, 'shortest_edge': 65536}},
                'response_format': {'type': 'json_schema', 'json_schema': {
                    'name': 'annotation', 'strict': True, 'schema': schema}}}
        namespace = getattr(self.args, 'cache_namespace', None)
        if namespace:
            body['cache_salt'] = namespace
            for part, attachment in zip((p for p in content if p['type']=='image_url'), attachments):
                part['uuid'] = namespace+':'+attachment['image_sha256']
        semantic = dict(body)
        semantic.pop('cache_salt',None)
        semantic['messages'] = [body['messages'][0],dict(role='user',content=[
            {k:v for k,v in part.items() if k!='uuid'} for part in content])]
        semantic_digest = hashlib.sha256(json.dumps(semantic,sort_keys=True).encode()).hexdigest()
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        folder = self.output/'calls'/f'{stage}_{digest[:12]}'
        path = folder/'answer.json'
        if path.exists():
            answer = json.loads(path.read_text())
            jsonschema.validate(answer, schema)
            with self.lock:
                self.counts['cache_hits'] += 1
            return answer
        write(folder/'request.json', {'prompt': prompt, 'role': role, 'schema': schema,
              'source_frames': attachments,
              'request_sha256': digest, 'semantic_request_sha256': semantic_digest,
              'cache_namespace': namespace, 'model': self.args.model,'max_tokens':tokens,'max_pixels':self.args.max_pixels,'resolution':{'width':int(os.environ.get('QWEN_RGB_WIDTH','960')),'height':int(os.environ.get('QWEN_RGB_HEIGHT','540'))},'physical_overlays':False})
        started = time.perf_counter()
        response = requests.post(self.args.endpoint.rstrip('/')+'/chat/completions', json=body, timeout=600)
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'response.json').write_text(response.text)
        response.raise_for_status()
        raw = response.json()
        if raw['choices'][0]['finish_reason'] != 'stop':
            raise ValueError('Model output truncated; no partial labels exported')
        answer = json.loads(raw['choices'][0]['message']['content'])
        jsonschema.validate(answer, schema)
        write(path, answer)
        write(folder/'metrics.json', {'seconds': time.perf_counter()-started,
              'usage': raw.get('usage', {}), 'images': len(frames),
              'client_queue_seconds': queue_seconds})
        with self.lock:
            self.counts['fresh_calls'] += 1
        print(stage, 'complete', flush=True)
        return answer


def run(args, request_gate=None):
    if not args.direct:
        raise ValueError('This restored variant supports direct annotation only; review is disabled')
    return run_direct(args, request_gate=request_gate)


def run_direct(args, request_gate=None):
    """One overview plus one label call per window; no model checks or retries."""
    rich = getattr(args, 'annotation_spec', 'simple') != 'simple'
    rich_prompt = ''
    if rich:
        source_prompt = (Path(__file__).parent/'specs'/args.annotation_spec/'local.txt').read_text()
        rich_prompt = source_prompt
        rich_prompt += '\nEach segment must contain only scene, left_hand, and right_hand descriptive fields plus separate start_time/end_time metadata. Use first and remaining, with start_time/end_time in each segment. Do not use a subtasks dictionary keyed by end times.'
    started = time.perf_counter()
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get('physical_overlays') or manifest.get('head_pose_file'):
        raise ValueError('RGB-only variant rejects physical overlays or geometry inputs')
    deferred = manifest.get('deferred_images')
    stream_input = getattr(args,'stream_input',False)
    if stream_input and (not deferred or args.image_storage!='memory'):
        raise ValueError('--stream-input requires deferred preparation and --image-storage memory')
    validate_manifest(manifest, check_images=not deferred)
    if deferred:
        from frame_provider import FrameProvider
        if stream_input:
            from streaming_provider import StreamingFrameProvider
            provider_type = StreamingFrameProvider
        else:
            provider_type = FrameProvider
        threads = args.decoder_threads if args.decoder_threads is not None else deferred.get('decoder_threads',4)
        provider = provider_type(manifest,storage=getattr(args,'image_storage','disk'),decoder_threads=threads,
            decode_pass=getattr(args,'decode_pass','two'),raw_cache_mib=getattr(args,'raw_cache_mib',2048),render_workers=getattr(args,'render_workers',1))
    else:
        provider = None
    output = Path(args.output).resolve()
    client = Client(args, output)
    client.hand_crop_mode = manifest.get('hand_crop_mode', manifest.get('deferred_images', {}).get('hand_crop_mode', 'legacy'))
    client.request_gate = request_gate
    if provider:
        client.image_provider = provider
    frames, duration = manifest['frames'], manifest['duration']
    head_motion = None
    if head_motion:
        head_motion.check_alignment(frames)
    stage_fields = {'start_time': NUM, 'end_time': NUM}
    compact_overview = getattr(args, 'compact_overview', False)
    if not compact_overview:
        stage_fields['description'] = TEXT
    overview_properties = {'description': TEXT, 'stages': {'type': 'array', 'items': obj(stage_fields)}}
    overview_context = getattr(args, 'overview_context', 'full')
    if overview_context == 'scene':
        overview_properties['scene_context'] = TEXT
    overview_schema = obj(overview_properties)
    overview_frames = sample(frames, 0, duration, .5, 12)
    if provider:
        provider.ensure(overview_frames)
    overview_start = time.perf_counter()
    overview_prompt = OVERVIEW+f'\nVideo duration: {duration} seconds.'
    if compact_overview:
        overview_prompt += '\nFor coarse stages, output only start_time and end_time, without per-stage prose. Retain the overall description.'
    if overview_context == 'scene':
        overview_prompt += ('\nAlso output scene_context for local scene recognition: only the environment, work area, and directly recognizable main object categories.'
                            'Do not include action order, hand roles, contact or grasp relations, open/closed states, inferred counts, purposes, or outcomes.'
                            'Omit unrecognizable categories. description still summarizes visible main activities without inventing unobserved details or outcomes.')
    overview = client.call('overview', overview_prompt,
                           overview_frames, overview_schema, 1200)
    overview_seconds = time.perf_counter()-overview_start
    local_background = overview['scene_context'] if overview_context == 'scene' else overview['description']
    write(output/'overview_context.json', dict(policy=overview_context, local_background=local_background,
        overview_description=overview['description'], stages=overview['stages']))
    jobs = windows(duration, overview['stages'], args.window)
    local_frames = [sample(frames, max(0, a-args.context), min(duration, z+args.context),
                           args.base_fps, args.max_images) for a, z in jobs]
    if provider and not stream_input:
        provider.plan_requests(local_frames)
        provider.ensure([f for group in local_frames for f in group])

    def process(job):
        index, (a, z) = job
        local = local_frames[index]
        prompt = (rich_prompt if rich else DRAFT)+f'\nTarget interval [{a},{z}) seconds; neighboring frames are context only.\nGlobal background for reference only: '+local_background
        if overview_context == 'scene':
            prompt += ('\nThe background only helps identify scene and object categories. It is not evidence for actions, hand identity, contact, counts, or outcomes in this window.'
                       'Those facts require the current window chronological RGB and corresponding measurements. Background must not override local frames; retain specific uncertainty when visibility is insufficient.')
        if head_motion:
            if rich:
                prompt += '\nMeasured camera-pose prior for this window (combine with chronological RGB when describing c): '+head_motion.summarize(a,z)['text']
            else:
                prompt += '\nleft/right/change describe only hands, objects, and environment changes, without head/view direction. The program adds measured pose information.'
        prompt += f'\nfirst must start at {a} seconds; remaining must continue sequentially through {z} seconds. Initial stationary or occluded intervals must also be annotated.'
        try:
            raw = client.call(f'w{index:04d}_label_direct', prompt, local, draft_schema(local, a, z, rich=rich), tokens=int(os.environ.get('QWEN_LOCAL_MAX_TOKENS','4400')) if rich else 2200)
        finally:
            if provider:
                provider.release(local)
        events = direct_events(raw, a, z)
        write(output/'windows'/f'w{index:04d}.json', dict(start_time=a,end_time=z,
            final={'subtasks':events},source_frames=[f['frame_index'] for f in local],review_performed=False))
        return events

    local_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if stream_input:
            futures = provider.schedule(local_frames,pool,lambda i:process((i,jobs[i])),
                workers=args.workers,prefetch=args.prefetch_windows)
            groups = [f.result() for f in futures]
        else:
            groups = list(pool.map(process,enumerate(jobs)))
        events = [event for group in groups for event in group]
    local_seconds = time.perf_counter()-local_start
    subtasks, measured = [], []
    for event in events:
        head = head_motion.summarize(event['start_time'],event['end_time']) if head_motion else None
        if head:
            measured.append(dict(start_time=event['start_time'],end_time=event['end_time'],**head))
        if rich:
            subtasks.append(dict(start_time=event['start_time'],end_time=event['end_time'],
                **{key:event[key] for key in ('scene','left_hand','right_hand')}))
            continue
        subtasks.append(dict(start_time=event['start_time'],end_time=event['end_time'],
            description='；'.join(s.strip('。；， ') for s in
                (event['left'],event['right'],event['change'],head['text'] if head else '') if s.strip())+'。'))
    if head_motion:
        write(output/'head_motion.json',dict(pose_source=str(head_motion.path),events=measured))
    write(output/'annotation.json',dict(description=overview['description'],subtasks=subtasks))
    write(output/'review.json',dict(review_performed=False,model_review_passed=None,human_verified=False,
        note='Direct mode: no blind observation, semantic review, relabel, seam check, global recheck or output repair.'))
    write(output/'run.json',dict(manifest=str(Path(args.manifest).resolve()),settings=vars(args),
        mode='direct',request_counts=client.counts,seconds=time.perf_counter()-started,
        windows=len(jobs),subtasks=len(subtasks),review_calls=0,relabel_calls=0,seam_calls=0,
        phase_seconds=dict(overview=overview_seconds,local_labels=local_seconds),
        image_preparation=provider.stats if provider else {'mode':'eager_prepared'},
        timing_scope='This execution only; cached calls do not measure model inference time.'))
    print(json.dumps(dict(output=str(output),mode='direct',subtasks=len(subtasks)),ensure_ascii=False),flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--endpoint', default='http://127.0.0.1:18112/v1')
    p.add_argument('--model', default='Qwen3.8-27B')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--window', type=float, default=8)
    p.add_argument('--context', type=float, default=.5)
    p.add_argument('--base-fps', type=float, default=1)
    p.add_argument('--max-images', type=int, default=20)
    p.add_argument('--max-pixels', type=int, default=2097152)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--annotation-spec', choices=['rgb3_native_direct'], default='rgb3_native_direct')
    p.add_argument('--direct', action='store_true', help='Overview and direct labels only; no observation/review/relabel/seam/global-recheck calls')
    p.add_argument('--image-storage', choices=['disk','memory'], default='disk', help='Storage for deferred JPEG bytes; memory mode writes no input images')
    p.add_argument('--render-workers', type=int, default=1, help='Process-wide shared workers for conversion, drawing, hand crops and JPEG encoding')
    p.add_argument('--decoder-threads', type=int, help='Override AUTO decoder threads; 0 retains PyAV defaults')
    p.add_argument('--decode-pass', choices=['two','single'], default='two', help='Single pass caches candidate YUV frames until the overview defines local windows')
    p.add_argument('--raw-cache-mib', type=float, default=2048, help='Single-pass raw-frame payload memory limit')
    p.add_argument('--stream-input', action='store_true', help='Overlap bounded image production and local model requests')
    p.add_argument('--prefetch-windows', type=int, default=1)
    p.add_argument('--cache-namespace', help='vLLM cache salt and image UUID namespace for isolated benchmark runs')
    p.add_argument('--compact-overview', action=argparse.BooleanOptionalAction, default=False,
                   help='Direct mode: omit unused per-stage prose; retain overall description and all stage boundaries')
    p.add_argument('--overview-context', choices=['full','scene'], default='full',
                   help='Direct mode: pass full overview prose, or a separate scene-only context from the same overview call')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if min(args.workers, args.window, args.context, args.base_fps) <= 0 or args.max_images < 2 or args.rounds < 0:
        raise SystemExit('Invalid sampling/concurrency configuration')
    run(args)
