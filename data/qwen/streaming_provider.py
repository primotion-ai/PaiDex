"""Bounded CPU producer for window images, overlapping unchanged GPU requests."""
from collections import defaultdict
import io
from pathlib import Path
from threading import BoundedSemaphore
import time

import av

from frame_provider import FrameProvider, InputRenderer, source_fingerprint


class StreamingFrameProvider(FrameProvider):
    def schedule(self, groups, executor, process, workers, prefetch=1):
        if self.storage != 'memory':
            raise ValueError('Streaming currently requires memory images')
        if workers < 1 or prefetch < 0:
            raise ValueError('Invalid streaming queue size')
        start = time.perf_counter()
        for item in self.config['sources']:
            if source_fingerprint(item['path']) != item:
                raise ValueError('Deferred image source changed; prepare a new output directory')
        self.plan_requests(groups)
        futures = [None]*len(groups)
        ready = BoundedSemaphore(workers+prefetch)
        waiting_seconds = 0.
        submitted = 0

        def submit(index):
            nonlocal waiting_seconds, submitted
            tick = time.perf_counter()
            ready.acquire()
            waiting_seconds += time.perf_counter()-tick
            try:
                future = executor.submit(process,index)
            except BaseException:
                ready.release()
                raise
            future.add_done_callback(lambda _:ready.release())
            futures[index] = future
            submitted += 1

        with self.lock:
            cached = set(self.images)
        pending = [{f['frame_index'] for f in group}-cached for group in groups]
        needed = defaultdict(list)
        for index, ids in enumerate(pending):
            for fid in ids:
                needed[fid].append(index)
        for index, ids in enumerate(pending):
            if not ids:
                submit(index)
        if needed:
            if self.painter is None:
                tick = time.perf_counter()
                self.painter = InputRenderer(self.config.get('lerobot_root'),self.config.get('data'),
                    hand_crop_mode=self.config.get('hand_crop_mode', 'legacy'), rgb_width=self.config.get('rgb_width'), rgb_height=self.config.get('rgb_height'))
                self.stats['renderer_seconds'] += time.perf_counter()-tick
            for fid, data, converted, drawn, encoded in self.encoded_frames(needed):
                with self.lock:
                    self.accept_encoded(fid, data, converted, drawn, encoded)
                consumers = needed.pop(fid)
                for index in consumers:
                    pending[index].remove(fid)
                    if not pending[index]:
                        submit(index)
                if not needed:
                    break
        if needed or any(f is None for f in futures):
            raise ValueError('Some windows could not be supplied with source images')
        self.stats['stream_producer_seconds'] = time.perf_counter()-start
        self.stats['stream_backpressure_seconds'] = waiting_seconds
        self.stats['stream_submitted_windows'] = submitted
        self.stats['stream_queue_limit'] = workers+prefetch
        return futures
