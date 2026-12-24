import bisect
import json
from collections import OrderedDict
from pathlib import Path
import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from .prepare import action_arrays


class Normalizer:
    def __init__(self, path):
        self.stats = json.loads(Path(path).read_text())
        self.low = np.asarray(self.stats["low"], dtype=np.float32)
        self.high = np.asarray(self.stats["high"], dtype=np.float32)

    def encode(self, values, mask):
        result = np.clip(2 * (values - self.low) / (self.high - self.low) - 1, -1, 1)
        return np.where(mask, result, 0).astype(np.float32)

    def decode(self, values):
        return (values + 1) / 2 * (self.high - self.low) + self.low


def read_image(path, time, size, tolerance):
    with av.open(path) as container:
        stream = container.streams.video[0]
        container.seek(
            max(0, int(time / stream.time_base)), stream=stream, backward=True
        )
        closest, distance = None, float("inf")
        for frame in container.decode(stream):
            timestamp = float(frame.pts * frame.time_base)
            delta = abs(timestamp - time)
            if delta < distance:
                closest, distance = frame, delta
            if timestamp >= time:
                break
        if closest is None or distance > tolerance:
            raise ValueError(
                f"Video/frame alignment failed at {time}s in {path}: delta={distance}"
            )
        return closest.to_image().resize((size, size), Image.Resampling.BILINEAR)


class EgoScaleDataset(Dataset):
    def __init__(self, manifest, normalization, config):
        self.records = [
            json.loads(line)
            for line in Path(manifest).read_text().splitlines()
            if line.strip()
        ]
        self.config = config
        self.normalizer = Normalizer(normalization)
        if self.normalizer.stats["fields"] != config["action_fields"]:
            raise ValueError(
                "Normalization action-field order disagrees with data config"
            )
        self.ends = []
        total = 0
        for r in self.records:
            total += len(r["starts"])
            self.ends.append(total)
        self.cache = OrderedDict()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _table(self, record):
        key = record["data"], record["episode_index"]
        if key not in self.cache:
            cols = list(
                dict.fromkeys(
                    [
                        "episode_index",
                        "timestamp",
                        "task_index",
                        *self.config["action_fields"],
                        *self.config["validity_fields"].values(),
                    ]
                )
            )
            table = pq.read_table(record["data"], columns=cols)
            self.cache[key] = table.filter(
                pc.equal(table["episode_index"], record["episode_index"])
            )
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ri = bisect.bisect_right(self.ends, index)
        record = self.records[ri]
        start = record["starts"][index - (self.ends[ri - 1] if ri else 0)]
        table = self._table(record)
        times = np.asarray(table["timestamp"].to_pylist())
        task_index = int(table["task_index"][start].as_py())
        instruction = record["tasks"][str(task_index)]
        # Half-open spans; do not invent a label for unannotated frames.
        spans = [
            s
            for s in record["spans"]
            if s["start_time"] <= times[start] < s["end_time"]
        ]
        subtask = spans[0].get("label") if len(spans) == 1 else None
        # State at observation t; targets strictly after t, never include current state as future action.
        state_values, state_valid = action_arrays(
            table.slice(start, 1),
            self.config["action_fields"],
            self.config["validity_fields"],
        )
        horizon = self.config["horizon"]
        chunk = table.slice(start + 1, horizon)
        dim = len(self.normalizer.low)
        action = np.zeros((horizon, dim), dtype=np.float32)
        mask = np.zeros_like(action, dtype=bool)
        if len(chunk):
            values, valid = action_arrays(
                chunk, self.config["action_fields"], self.config["validity_fields"]
            )
            # Never supervise a different instruction across the target horizon.
            valid &= np.asarray(chunk["task_index"].to_pylist())[:, None] == task_index
            action[: len(chunk)] = self.normalizer.encode(values, valid)
            mask[: len(chunk)] = valid
        histories = [
            max(0, start - k * self.config["history_step"])
            for k in reversed(range(self.config["history_frames"]))
        ]
        images = []
        for frame_index in histories:
            for key in self.config["video_keys"]:
                if key in record["videos"]:
                    video = record["videos"][key]
                    images.append(
                        read_image(
                            video["path"],
                            times[frame_index] + video["offset"],
                            self.config["image_size"],
                            1.5 / record["fps"],
                        )
                    )
        return {
            "instruction": instruction,
            "subtask": subtask,
            "images": images,
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(mask),
            "state": torch.from_numpy(
                self.normalizer.encode(state_values, state_valid)[0]
            ),
            "package": record["package"],
            "timestamp": float(times[start]),
        }
