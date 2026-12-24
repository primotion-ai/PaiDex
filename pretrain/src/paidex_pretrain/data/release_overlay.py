"""Read frozen, optional chunk-label overlays for a training worker."""
import os
from pathlib import Path
import sqlite3

class EgoscaleSubtaskOverlay:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.connection = None
        self.pid = None
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def find(self, package, timestamp, last_timestamp):
        parts = Path(package).parts
        if 'egoscale-data' not in parts:
            return None
        key = '/'.join(parts[parts.index('egoscale-data') + 1:])
        rows = self._covered_rows(key, round(timestamp * 1_000_000),
                                  round(last_timestamp * 1_000_000) + 1)
        if not rows:
            return None
        _, _, scene, left, right, task = rows[0]
        return task, {'scene': scene, 'left_hand': left, 'right_hand': right}

    def _covered_rows(self, key, start, end):
        if self.pid != os.getpid():
            self.close()
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro&immutable=1', uri=True)
            self.pid = os.getpid()
        rows = self.connection.execute(
            'select s.start_us,s.end_us,s.scene,s.left_hand,s.right_hand,t.task '
            'from tasks t join segments s on s.task_id=t.id '
            'where t.path=? and s.start_us<? and s.end_us>? order by s.start_us',
            (key,end,start)).fetchall()
        cursor = start
        for first, last, *_ in rows:
            if first > cursor or last <= cursor:
                return None
            cursor = last
        return rows if cursor >= end else None

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.pid = None

    def __getstate__(self):
        return dict(path=self.path, connection=None, pid=None)


class Human100KSubtaskOverlay(EgoscaleSubtaskOverlay):
    def find(self, episode_id, observation_row, last_action_row):
        if not episode_id or not 0 <= observation_row < last_action_row:
            return None
        # The released episodes start at source frame zero and use a 30 FPS frame clock.
        rows = self._covered_rows(episode_id, round(observation_row * 1_000_000 / 30),
                                  round(last_action_row * 1_000_000 / 30) + 1)
        if not rows:
            return None
        _, _, scene, left, right, task = rows[0]
        return task, {'scene': scene, 'left_hand': left, 'right_hand': right}


class EgoStandardSubtaskOverlay(EgoscaleSubtaskOverlay):
    def find(self, source_key, timestamp, last_timestamp):
        rows = self._covered_rows(source_key, round(timestamp * 1_000_000),
                                  round(last_timestamp * 1_000_000) + 1)
        if not rows:
            return None
        _, _, scene, left, right, task = rows[0]
        return task, {'scene': scene, 'left_hand': left, 'right_hand': right}


class PublishedHumanSubtaskOverlay(EgoscaleSubtaskOverlay):
    """A frozen video-keyed overlay with per-episode offsets into shared raw videos."""
    @staticmethod
    def video_key(video):
        marker = 'human-1m-100k/'
        value = str(video)
        if marker in value:
            return value.split(marker, 1)[1]
        return value if value.startswith('oss_') else None

    def _ensure(self):
        if self.pid != os.getpid():
            self.close()
            from collections import OrderedDict
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro&immutable=1', uri=True)
            self.pid = os.getpid()
            self.timelines = OrderedDict()
            self.clocks = OrderedDict()

    def find(self, video, episode_id, observation_row, last_action_row, bundle):
        from bisect import bisect_right
        key = self.video_key(video)
        if key is None or not episode_id or not 0 <= observation_row < last_action_row:
            return None
        self._ensure()
        ck = (key, episode_id)
        if ck not in self.clocks:
            self.clocks[ck] = self.connection.execute(
                'select start_us,frames,batch from episodes where video=? and episode_id=?', ck).fetchone()
            if len(self.clocks) > 1024:
                self.clocks.popitem(last=False)
        self.clocks.move_to_end(ck)
        clock = self.clocks[ck]
        if clock is None or clock[2] != bundle or last_action_row >= clock[1]:
            return None
        origin_frame = round(clock[0] * 30 / 1_000_000)
        start = round((origin_frame + observation_row) * 1_000_000 / 30)
        end = round((origin_frame + last_action_row) * 1_000_000 / 30) + 1
        if key not in self.timelines:
            task = self.connection.execute('select id,task from tasks where path=?', (key,)).fetchone()
            rows = [] if task is None else self.connection.execute(
                'select start_us,end_us,scene,left_hand,right_hand from segments where task_id=? order by start_us',
                (task[0],)).fetchall()
            self.timelines[key] = (None if task is None else task[1], rows, [r[0] for r in rows])
            if len(self.timelines) > 128:
                self.timelines.popitem(last=False)
        self.timelines.move_to_end(key)
        task, rows, starts = self.timelines[key]
        i = bisect_right(starts, start) - 1
        if i < 0 or rows[i][1] <= start:
            return None
        anchor = rows[i]
        cursor = anchor[1]
        while cursor < end:
            i += 1
            if i >= len(rows) or rows[i][0] != cursor:
                return None
            cursor = rows[i][1]
        return task, dict(zip(('scene', 'left_hand', 'right_hand'), anchor[2:]))

    def close(self):
        super().close()
        if hasattr(self, 'timelines'):
            self.timelines.clear()
        if hasattr(self, 'clocks'):
            self.clocks.clear()


class AlignedStreamSubtaskOverlay(EgoscaleSubtaskOverlay):
    """Frozen label assignments for selected slots in converted packs."""

    def pack_labels(self, pack_id, mask):
        from struct import iter_unpack

        if self.pid != os.getpid():
            self.close()
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro&immutable=1', uri=True)
            self.pid = os.getpid()
        record = self.connection.execute(
            'select mask,labels from packs where id=?', (pack_id,)).fetchone()
        if record is None or record[0] != mask:
            raise ValueError(f'Missing aligned label assignments for pack {pack_id}')
        slots = [i for i in range(32) if mask & (1 << i)]
        ids = [i for i, in iter_unpack('<I', record[1])]
        if len(slots) != len(ids):
            raise ValueError(f'Wrong aligned label count for pack {pack_id}')
        placeholders = ','.join('?' for _ in ids)
        rows = self.connection.execute(
            f'select id,task,scene,left_hand,right_hand from labels where id in ({placeholders})',
            ids).fetchall()
        labels = {i: (task, dict(scene=scene, left_hand=left, right_hand=right))
                  for i, task, scene, left, right in rows}
        if len(labels) != len(set(ids)):
            raise ValueError(f'Missing aligned text for pack {pack_id}')
        return {slot: labels[i] for slot, i in zip(slots, ids)}
