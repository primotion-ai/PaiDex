import os
"""Render selected source frames with exactly the eager preparation image recipe."""
import io
import json
from pathlib import Path
from threading import Lock, local
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from copy import copy
import time
from functools import partial
from collections import Counter

import av
from PIL import Image


_RENDER_POOLS = {}
_RENDER_POOL_LOCK = Lock()


def render_pool(workers):
    # One process-wide pool, shared by all videos. Avoid videos × workers threads.
    with _RENDER_POOL_LOCK:
        if workers not in _RENDER_POOLS:
            _RENDER_POOLS[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='image-render')
        return _RENDER_POOLS[workers]


class InputRenderer:
    """Source RGB resized with LANCZOS: no crop, labels, skeleton or trajectories."""
    def __init__(self, lerobot_root=None, data=None, hand_crop_mode='legacy', rgb_width=None, rgb_height=None):
        if lerobot_root or data:raise ValueError('Physical inputs disabled in RGB-only variant')
        self.renderer = None
        self.rgb_width = int(rgb_width if rgb_width is not None else os.environ.get('QWEN_RGB_WIDTH','960'))
        self.rgb_height = int(rgb_height if rgb_height is not None else os.environ.get('QWEN_RGB_HEIGHT','540'))
    def fork(self):return self
    def draw(self, image, index, timestamp):
        width, height = self.rgb_width, self.rgb_height
        if width and height:
            from PIL import Image
            return image.resize((width, height), Image.Resampling.LANCZOS)
        return image


def source_fingerprint(path):
    p = Path(path).resolve()
    stat = p.stat()
    return dict(path=str(p), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def packet_index(video, measured_times):
    """Index MP4 display timestamps without decoding, checked against physical rows.

    Return None for unsupported layouts so the caller uses the original decoder.
    """
    with av.open(video) as container:
        stream = container.streams.video[0]
        if (stream.codec_context.name not in ('h264','hevc') or not stream.frames
                or stream.frames != len(measured_times) or not stream.average_rate):
            return None
        timestamps = sorted(float(p.pts*stream.time_base) for p in container.demux(stream)
                            if p.size and p.pts is not None)
        if len(timestamps) != stream.frames or any(a >= b for a,b in zip(timestamps,timestamps[1:])):
            return None
        origin = timestamps[0]
        times = [t-origin for t in timestamps]
        if any(abs(a-b)>1e-5 for a,b in zip(times,measured_times)):
            return None
        return dict(times=times,origin=origin,rate=float(stream.average_rate),
                    width=stream.width,height=stream.height)


class FrameProvider:
    """Selected JPEGs with optional single-pass raw-frame caching."""
    def __init__(self, manifest, storage='disk', decoder_threads=4,
                 decode_pass='two', raw_cache_mib=2048, render_workers=1):
        if storage not in ('disk','memory'):
            raise ValueError('Unknown image storage')
        if decoder_threads < 0 or decode_pass not in ('two','single') or raw_cache_mib <= 0:
            raise ValueError('Invalid decoder configuration')
        if render_workers < 1:
            raise ValueError('render_workers must be positive')
        self.render_workers = render_workers
        self.render_local = local()
        self.manifest = manifest
        self.storage = storage
        self.decoder_threads = decoder_threads
        self.decode_pass = decode_pass
        self.raw_limit = int(raw_cache_mib*1024**2)
        self.raw_frames = None
        self.images = {}
        self.references = None
        self.config = manifest['deferred_images']
        self.catalog = {f['frame_index']: f for f in manifest['frames']}
        self.lock = Lock()
        self.painter = None
        self.stats = dict(rendered_frames=0, cache_hits=0, decode_passes=0,
                          hand_crop_mode=self.config.get('hand_crop_mode', 'legacy'),
                          seconds=0., renderer_seconds=0., convert_seconds=0.,
                          draw_seconds=0., jpeg_seconds=0., storage=storage,
                          live_jpeg_bytes=0, peak_jpeg_bytes=0, released_frames=0,
                          decoder_threads=decoder_threads,decode_pass=decode_pass,render_workers=render_workers,
                          decode_next_seconds=0.,raw_live_bytes=0,raw_peak_bytes=0)

    def decoded(self, container, stream):
        if self.decoder_threads:
            stream.thread_type = 'AUTO'
            stream.codec_context.thread_count = self.decoder_threads
        iterator = iter(container.decode(stream))
        while True:
            tick = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                self.stats['decode_next_seconds'] += time.perf_counter()-tick
                return
            self.stats['decode_next_seconds'] += time.perf_counter()-tick
            yield frame

    def discard_raw(self, fid):
        if self.raw_frames is not None and fid in self.raw_frames:
            frame = self.raw_frames.pop(fid)
            self.stats['raw_live_bytes'] -= sum(p.buffer_size for p in frame.planes)

    def load_raw_pool(self):
        self.raw_frames = {}
        self.stats['decode_passes'] += 1
        try:
            with av.open(self.manifest['source']) as container:
                stream = container.streams.video[0]
                for fid, frame in enumerate(self.decoded(container,stream)):
                    if fid not in self.catalog:
                        continue
                    timestamp = float(frame.pts*frame.time_base)-self.manifest['source_pts_origin_seconds']
                    if abs(timestamp-self.catalog[fid]['time'])>1e-5:
                        raise ValueError('Deferred source frame timestamp mismatch')
                    size = sum(p.buffer_size for p in frame.planes)
                    # Cache native frames before rendering. A long/high-resolution
                    # source can exceed the budget even when requested JPEGs are small.
                    estimated = size * len(self.catalog)
                    if (not self.raw_frames and estimated > self.raw_limit) or self.stats['raw_live_bytes']+size > self.raw_limit:
                        self.raw_frames.clear()
                        self.raw_frames = None
                        self.stats['raw_live_bytes'] = 0
                        self.stats['requested_decode_pass'] = 'single'
                        self.stats['decode_pass'] = self.decode_pass = 'two'
                        self.stats['raw_cache_fallback'] = 'native_frame_pool_exceeds_budget'
                        self.stats['raw_estimated_bytes'] = estimated
                        print('Native frame pool exceeds raw cache budget; using two-pass decoding', flush=True)
                        return
                    self.raw_frames[fid] = frame
                    self.stats['raw_live_bytes'] += size
                    self.stats['raw_peak_bytes'] = max(self.stats['raw_peak_bytes'],self.stats['raw_live_bytes'])
        except BaseException:
            self.raw_frames.clear()
            self.stats['raw_live_bytes'] = 0
            raise
        if set(self.raw_frames) != set(self.catalog):
            raise ValueError('Source frame pool is incomplete')

    def selected_frames(self, missing):
        if self.decode_pass == 'single':
            if self.raw_frames is None:
                self.load_raw_pool()
            if self.decode_pass == 'single':
                for fid in sorted(missing):
                    yield fid,self.raw_frames[fid]
                return
        self.stats['decode_passes'] += 1
        final = max(missing)
        with av.open(self.manifest['source']) as container:
            stream = container.streams.video[0]
            for fid,frame in enumerate(self.decoded(container,stream)):
                if fid in missing:
                    yield fid,frame
                if fid >= final:
                    break

    def get_jpeg(self, frame):
        if self.storage == 'disk':
            return Path(frame['path']).read_bytes()
        with self.lock:
            return self.images[frame['frame_index']]

    def plan_requests(self, groups):
        if self.raw_frames is not None:
            needed = {f['frame_index'] for group in groups for f in group}
            for fid in list(self.raw_frames):
                if fid not in needed:
                    self.discard_raw(fid)
        if self.storage != 'memory':
            return
        with self.lock:
            self.references = Counter(i for group in groups for i in {f['frame_index'] for f in group})
            for i in list(self.images):
                if not self.references[i]:
                    self.stats['live_jpeg_bytes'] -= len(self.images.pop(i))
                    self.stats['released_frames'] += 1

    def release(self, frames):
        if self.storage != 'memory' or self.references is None:
            return
        with self.lock:
            for i in {f['frame_index'] for f in frames}:
                self.references[i] -= 1
                if self.references[i] < 0:
                    raise ValueError('Image request released more than once')
                if not self.references[i] and i in self.images:
                    self.stats['live_jpeg_bytes'] -= len(self.images.pop(i))
                    self.stats['released_frames'] += 1

    def encode_one(self, item):
        fid, frame = item
        entry = self.catalog[fid]
        timestamp = float(frame.pts*frame.time_base)-self.manifest['source_pts_origin_seconds']
        if abs(timestamp-entry['time'])>1e-5:
            raise ValueError('Deferred source frame timestamp mismatch')
        painter = self.painter
        if self.render_workers > 1:
            if not hasattr(self.render_local, 'painter'):
                self.render_local.painter = self.painter.fork()
            painter = self.render_local.painter
        tick = time.perf_counter()
        image = frame.to_image()
        if image.mode != 'RGB':
            image = image.convert('RGB')
        converted = time.perf_counter()-tick
        tick = time.perf_counter()
        image = painter.draw(image, fid, timestamp)
        drawn = time.perf_counter()-tick
        tick = time.perf_counter()
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=90)
        encoded = time.perf_counter()-tick
        return fid, buffer.getvalue(), converted, drawn, encoded

    def encoded_frames(self, missing):
        iterator = iter(self.selected_frames(missing))
        while True:
            # Bounded raw references/results, never an unbounded whole-video task queue.
            batch = list(islice(iterator, max(1, self.render_workers*2)))
            if not batch:
                return
            results = map(self.encode_one, batch) if self.render_workers == 1 else render_pool(self.render_workers).map(self.encode_one, batch)
            for result in results:
                yield result

    def accept_encoded(self, fid, data, converted, drawn, encoded):
        # Called by the producer only. Timing sums are CPU task time, not wall time.
        self.stats['convert_seconds'] += converted
        self.stats['draw_seconds'] += drawn
        self.stats['jpeg_seconds'] += encoded
        if self.storage == 'memory':
            self.images[fid] = data
            self.stats['live_jpeg_bytes'] += len(data)
            self.stats['peak_jpeg_bytes'] = max(self.stats['peak_jpeg_bytes'],self.stats['live_jpeg_bytes'])
        else:
            target = Path(self.catalog[fid]['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.tmp')
            temporary.write_bytes(data)
            temporary.replace(target)
        self.stats['rendered_frames'] += 1
        self.discard_raw(fid)

    def ensure(self, frames):
        with self.lock:
            start = time.perf_counter()
            # Fail on changed sources instead of silently using old cached images.
            for item in self.config['sources']:
                if source_fingerprint(item['path']) != item:
                    raise ValueError('Deferred image source changed; prepare a new output directory')
            unique = {f['frame_index']: f for f in frames}
            for i, f in unique.items():
                if f != self.catalog.get(i):
                    raise ValueError('Frame does not belong to this deferred manifest')
            missing = {i: f for i, f in unique.items() if
                       (i not in self.images if self.storage=='memory' else not Path(f['path']).is_file())}
            self.stats['cache_hits'] += len(unique)-len(missing)
            if not missing:
                self.stats['seconds'] += time.perf_counter()-start
                return
            if self.painter is None:
                init = time.perf_counter()
                self.painter = InputRenderer(self.config.get('lerobot_root'), self.config.get('data'),
                    hand_crop_mode=self.config.get('hand_crop_mode', 'legacy'), rgb_width=self.config.get('rgb_width'), rgb_height=self.config.get('rgb_height'))
                self.stats['renderer_seconds'] += time.perf_counter()-init
            for i, data, converted, drawn, encoded in self.encoded_frames(missing):
                self.accept_encoded(i, data, converted, drawn, encoded)
                del missing[i]
            if missing:
                raise ValueError(f'Missing source frames: {list(missing)}')
            self.stats['seconds'] += time.perf_counter()-start
