"""Load the independent extracted image/32-action dataset without source videos."""

import bisect
import json
import io
import os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from .dataset import Normalizer
from .left_camera_frame import (REPRESENTATION as CAMERA_REPRESENTATION, GT_REPRESENTATION,
    LEFT_CAMERA_KEY, CameraNormalizer, encode_camera_gt)
from .gt_archive import CameraGTArchive
from .hand_frame import (
    REPRESENTATION,
    SymmetricNormalizer,
    encode_window,
    append_head_pose,
    HEAD_STATE_REPRESENTATION,
)


class ImageActionDataset(Dataset):
    def __new__(cls, manifest=None, normalization=None, config=None):
        if cls is ImageActionDataset and config is not None and config.get("storage_format") == "video32_joint67_h265_crf18_intra_v1":
            from .video32_h265_dataset import Video32Dataset
            return Video32Dataset(manifest, normalization, config)
        if cls is ImageActionDataset and config is not None and config.get("storage_format") == "video32_joint67_ffv1_v1":
            from .video32_dataset import Video32Dataset
            return Video32Dataset(manifest, normalization, config)
        if cls is ImageActionDataset and config is not None and config.get("storage_format") == "fused_left_camera_wuji_B_v1":
            if config.get('head_motion_target'):
                from .joint67_dataset import Joint67Dataset
                return Joint67Dataset(manifest, normalization, config)
            from .joint58_dataset import Joint58Dataset
            return Joint58Dataset(manifest, normalization, config)
        if cls is ImageActionDataset and config is not None and config.get("storage_format") == "fused_left_camera_v2_identity_head":
            from .fused_left_camera_dataset import FusedLeftCameraDataset
            return FusedLeftCameraDataset(manifest, normalization, config)
        return super().__new__(cls)

    def __init__(self, manifest, normalization, config):
        if config.get("action_delta_mode", "observation") != "observation":
            raise ValueError("Previous-frame delta requires fused_left_camera_v2_identity_head storage")
        self.root = Path(manifest).resolve().parent
        self.shards = [
            json.loads(line)
            for line in Path(manifest).read_text().splitlines()
            if line.strip()
        ]
        stats = json.loads(Path(normalization).read_text())
        self.root = Path(stats.get("data_root", self.root)).resolve()
        self.representation = stats.get("representation", "absolute_world")
        self.is_camera = self.representation == CAMERA_REPRESENTATION
        self.gt_root = Path(stats["gt_root"]).resolve() if self.is_camera else None
        if self.is_camera and config.get("video_keys") != [LEFT_CAMERA_KEY]:
            raise ValueError("Left camera branch requires exactly the left observation image")
        self.is_delta = self.representation in (REPRESENTATION, CAMERA_REPRESENTATION)
        self.normalizer = (
            CameraNormalizer(stats) if self.is_camera else
            SymmetricNormalizer(stats) if self.is_delta else Normalizer(normalization)
        )
        self.state_normalizer = (
            CameraNormalizer(stats, "state") if self.is_camera else
            SymmetricNormalizer(stats, "state") if self.is_delta else self.normalizer
        )
        self.config = config
        points = config.get("action_keypoint_indices")
        self.action_coordinate_indices = None
        if points is not None:
            if (not self.is_delta or len(self.normalizer.low) != 126
                or not points or len(set(points)) != len(points)
                or any(type(j) is not int or not 0 <= j < 21 for j in points)):
                raise ValueError("Action keypoint selection requires unique indices 0..20 and 126D delta data")
            self.action_coordinate_indices = np.array(
                [hand * 63 + joint * 3 + axis for hand in range(2)
                 for joint in points for axis in range(3)], dtype=np.int64)
        self.action_dim = (len(self.action_coordinate_indices)
                           if self.action_coordinate_indices is not None
                           else len(self.normalizer.low))
        self.include_head = (
            stats.get("state_representation") == HEAD_STATE_REPRESENTATION
        )
        if bool(config.get("include_head_pose", False)) != self.include_head:
            raise ValueError(
                "Head state configuration disagrees with dataset; rebuild dataset"
            )
        if config.get("representation") and config["representation"] != stats.get(
            "representation"
        ):
            raise ValueError(
                "Configured representation disagrees with dataset; rebuild dataset"
            )
        if self.normalizer.stats["fields"] != config["action_fields"]:
            raise ValueError("Action fields disagree with dataset normalization")
        self.ends = []
        total = 0
        for shard in self.shards:
            total += shard["length"]
            self.ends.append(total)
        self.tables = OrderedDict()
        self.actions = OrderedDict()
        self.image_archives = OrderedDict()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        position = bisect.bisect_right(self.ends, index)
        shard = self.shards[position]["shard"]
        if shard not in self.tables:
            if self.is_camera:
                import hashlib
                payload = (self.root / shard).read_bytes()
                expected = self.shards[position]["source_samples_sha256"]
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("Source sample shard changed after GT conversion")
                self.tables[shard] = pq.read_table(io.BytesIO(payload))
            else:
                self.tables[shard] = pq.read_table(self.root / shard)
            while len(self.tables) > 2:
                self.tables.popitem(last=False)
        table = self.tables[shard]
        self.tables.move_to_end(shard)
        local_index = index - (self.ends[position - 1] if position else 0)
        if "row_indices" in self.shards[position]:
            local_index = self.shards[position]["row_indices"][local_index]
        row = table.slice(local_index, 1).to_pylist()[0]
        # Select requested cameras by exact key, using their original archive indices.
        available_views = row["video_keys"]
        requested_views = self.config.get("video_keys") or available_views
        if len(set(available_views)) != len(available_views) or len(set(requested_views)) != len(requested_views):
            raise ValueError("Camera keys must be unique")
        if len(row["image_paths"]) != len(available_views):
            raise ValueError("Image paths and camera keys disagree")
        missing = [key for key in requested_views if key not in available_views]
        if missing:
            raise ValueError(f"Missing configured camera views: {missing}")
        selected_views = [available_views.index(key) for key in requested_views]
        if self.is_camera:
            entry = self.shards[position]
            path = entry["gt_path"]
            if path not in self.actions:
                archive = CameraGTArchive(self.gt_root / path)
                if (str(archive['representation']) != GT_REPRESENTATION or
                    str(archive['source_samples_sha256']) != entry['source_samples_sha256'] or
                    str(archive['source_actions_sha256']) != entry['source_actions_sha256']):
                    archive.close()
                    raise ValueError('GT archive lineage/representation mismatch')
                self.actions[path] = archive
                while len(self.actions) > 2:
                    _, evicted = self.actions.popitem(last=False); evicted.close()
            self.actions.move_to_end(path)
            archive = self.actions[path]
            if (int(archive['row_indices'][local_index]) != local_index or
                int(archive['observation_rows'][local_index]) != row['observation_row'] or
                int(archive['state_indices'][local_index]) != row['state_index'] or
                not np.array_equal(archive['action_indices'][local_index], row['action_indices']) or
                float(archive['timestamps'][local_index]) != row['timestamp'] or
                not np.array_equal(archive['action_timestamps'][local_index], row['action_timestamps']) or
                not np.array_equal(archive['camera_pose_world'][local_index], row['head_pose'])):
                raise ValueError('GT row does not match source observation/actions/pose')
            values, state, metadata = encode_camera_gt(
                archive['state_left_camera'][local_index],
                archive['gt_left_camera'][local_index], archive['camera_pose_world'][local_index])
            if len(values) != self.config['horizon']:
                raise ValueError('Camera GT horizon mismatch')
            mask = np.ones_like(values, dtype=bool)
        else:
            path = row["action_path"]
            if path not in self.actions:
                with np.load(self.root / path, allow_pickle=False) as archive:
                    self.actions[path] = {
                        "actions": archive["actions"],
                        "deltas": archive["deltas"] if "deltas" in archive.files else None,
                    }
                while len(self.actions) > 2:
                    self.actions.popitem(last=False)
            self.actions.move_to_end(path)
            raw = self.actions[path]["actions"]
            values = raw[row["action_indices"]]
            if len(values) != self.config["horizon"]:
                raise ValueError(
                    "Extracted action horizon disagrees with model config; no silent truncation"
                )
            if not np.isfinite(values).all():
                raise ValueError("Extracted action contains invalid coordinates")
            mask = np.ones_like(values, dtype=bool)
            state = raw[row["state_index"]]
            metadata = {}
            if self.is_delta:
                if row.get("representation") != REPRESENTATION:
                    raise ValueError("Shard representation disagrees with normalization")
                deltas = self.actions[path]["deltas"]
                if row.get("delta_index", -1) >= 0:
                    if deltas is None:
                        raise ValueError("Materialized delta missing from action archive")
                    _, state, metadata = encode_window(state, state[None])
                    values = deltas[row["delta_index"]]
                    if values.shape != mask.shape or not np.isfinite(values).all():
                        raise ValueError("Invalid materialized delta")
                else:
                    values, state, metadata = encode_window(state, values)
        if self.include_head:
            state = append_head_pose(state, row["head_pose"])
            metadata["head_pose"] = np.asarray(row["head_pose"], dtype=np.float64)
        # Normalize with the original per-coordinate statistics before selecting
        # targets; state and wrist-frame construction still use all 21 points.
        encoded_action = self.normalizer.encode(values, mask)
        if self.action_coordinate_indices is not None:
            encoded_action = encoded_action[:, self.action_coordinate_indices]
            mask = mask[:, self.action_coordinate_indices]
        images = []
        for view in selected_views:
            name = row["image_paths"][view]
            if row.get("image_archive"):
                archive_path = row["image_archive"]
                if archive_path not in self.image_archives:
                    self.image_archives[archive_path] = (self.root / archive_path).open(
                        "rb"
                    )
                    while len(self.image_archives) > 2:
                        _, handle = self.image_archives.popitem(last=False)
                        handle.close()
                self.image_archives.move_to_end(archive_path)
                length = row["image_lengths"][view]
                payload = os.pread(
                    self.image_archives[archive_path].fileno(),
                    length,
                    row["image_offsets"][view],
                )
                if len(payload) != length:
                    raise ValueError("Truncated PNG archive")
                image_source = io.BytesIO(payload)
            else:
                image_source = self.root / name
            with Image.open(image_source) as image:
                rgb = image.convert("RGB")
                size = self.config["image_size"]
                if self.config.get("image_resize_mode") == "short_edge":
                    scale = size / min(rgb.size)
                    target = tuple(max(size, round(edge * scale)) for edge in rgb.size)
                else:
                    target = (size, size)
                images.append(rgb if rgb.size == target else rgb.resize(target))
        return {
            "instruction": row["instruction"],
            "subtask": row["subtask"],
            "images": images,
            "state": torch.from_numpy(
                self.state_normalizer.encode(state, np.ones_like(state, dtype=bool))
            ),
            "action": torch.from_numpy(encoded_action),
            "action_mask": torch.from_numpy(mask),
            "package": row["source_package"],
            "timestamp": row["timestamp"],
            "representation": self.representation if self.is_delta else "absolute_world",
            "action_coordinate_indices": self.action_coordinate_indices,
            **metadata,
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        # File descriptors and Arrow caches must not be pickled into spawned loaders.
        for key in ("tables", "actions", "image_archives"):
            state[key] = OrderedDict()
        return state

    def __del__(self):
        if getattr(self, "is_camera", False):
            for archive in getattr(self, "actions", {}).values(): archive.close()
        for handle in getattr(self, "image_archives", {}).values():
            handle.close()
