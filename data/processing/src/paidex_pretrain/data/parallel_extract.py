"""Bounded, resumable multiprocess EgoScale -> packed PNG + fixed-frame delta.

One job per logical package name; duplicate source copies are fallback candidates.
SQLite holds discovery/progress, so neither all samples nor all jobs live in RAM.
Workers atomically publish package directories. TAR is uncompressed because PNG
is already compressed; offsets support O(1) image reads without tar scanning.
"""

import argparse
import ctypes
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
import time
import uuid

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from .extract import source_package
from .hand_frame import (
    REPRESENTATION,
    encode_window,
    append_head_pose,
    initial_state_scale,
    HEAD_STATE_REPRESENTATION,
)
from .prepare import split_for

VERSION = 1


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


@contextmanager
def run_lock(output):
    with (output / ".extract.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another extractor is writing this output") from exc
        yield


_DECODE_DEVICE = None


def initialize_worker(decode_devices=None, png_encoder="pillow"):
    global _DECODE_DEVICE
    identity = multiprocessing.current_process()._identity
    if decode_devices:
        _DECODE_DEVICE = decode_devices[
            ((identity[-1] - 1) if identity else 0) % len(decode_devices)
        ]
    if png_encoder == "opencv":
        import cv2

        cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def package_directories(roots):
    """Visit only directory entries; skip descendants once a package is found."""
    for root in roots:
        stack = [Path(root)]
        while stack:
            directory = stack.pop()
            if directory.name.startswith("session_") and "_task_" in directory.name:
                yield directory
                continue
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(
                        follow_symlinks=False
                    ) and not entry.name.startswith("."):
                        stack.append(Path(entry.path))


_CUDA_CONTEXTS = {}
_CUDA_DRIVER = None


def retain_cuda_context(device):
    """Keep FFmpeg's primary context alive across short videos in this worker."""
    global _CUDA_DRIVER
    device = int(device)
    if device in _CUDA_CONTEXTS:
        return
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDevicePrimaryCtxRetain.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
    ]
    ordinal, context = ctypes.c_int(), ctypes.c_void_p()
    for status in (driver.cuInit(0), driver.cuDeviceGet(ctypes.byref(ordinal), device)):
        if status:
            raise RuntimeError(f"CUDA device initialization failed: {status}")
    status = driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), ordinal)
    if status:
        raise RuntimeError(f"CUDA primary context retain failed: {status}")
    _CUDA_DRIVER = driver
    _CUDA_CONTEXTS[device] = context
    # The process owns this reference for its lifetime; the CUDA driver releases
    # its resources at worker exit, after all FFmpeg decoders have closed.


def pack_video(
    path,
    targets,
    writer,
    view,
    size,
    compression,
    tolerance,
    offset,
    resize_mode="stretch",
    decode_backend="cpu",
    decode_device="0",
    fallback_events=None,
    png_threads=1,
    png_encoder="pillow",
    decode_threads=1,
    png_strategy=0,
    png_filter=None,
):
    """Use bounded CUDA decoding when requested; retry software without orphans."""
    arguments = (
        path,
        targets,
        writer,
        view,
        size,
        compression,
        tolerance,
        offset,
        resize_mode,
    )
    checkpoint, member_count = writer.offset, len(writer.members)
    try:
        return _pack_video(
            *arguments,
            decode_backend=decode_backend,
            decode_device=decode_device,
            png_threads=png_threads,
            png_encoder=png_encoder,
            decode_threads=decode_threads,
            png_strategy=png_strategy,
            png_filter=png_filter,
        )
    except (
        av.error.FFmpegError,
        RuntimeError,
        ValueError,
        ImportError,
        OSError,
    ) as exc:
        if decode_backend != "cuda":
            raise
        writer.fileobj.seek(checkpoint)
        writer.fileobj.truncate()
        writer.offset = checkpoint
        del writer.members[member_count:]
        event = {"view": view, "device": str(decode_device), "error": str(exc)}
        if fallback_events is not None:
            fallback_events.append(event)
        return _pack_video(
            *arguments,
            decode_backend="cpu",
            png_threads=png_threads,
            png_encoder=png_encoder,
            decode_threads=decode_threads,
            png_strategy=png_strategy,
            png_filter=png_filter,
        )


def _pack_video(
    path,
    targets,
    writer,
    view,
    size,
    compression,
    tolerance,
    offset,
    resize_mode="stretch",
    decode_backend="cpu",
    decode_device="0",
    png_threads=1,
    png_encoder="pillow",
    decode_threads=1,
    png_strategy=0,
    png_filter=None,
):
    """Decode once, nearest PTS, resize before RGB conversion, no temporary PNGs."""
    ordered = sorted(targets.items(), key=lambda item: item[1])
    cursor = 0
    previous = None
    records = {}
    options = {}
    if decode_backend == "cuda":
        retain_cuda_context(decode_device)
        from av.codec.hwaccel import HWAccel

        options["hwaccel"] = HWAccel(
            device_type="cuda",
            device=str(decode_device),
            allow_software_fallback=False,
            is_hw_owned=True,
        )

    def encode_png(image):
        if png_encoder == "imagecodecs":
            import imagecodecs

            return imagecodecs.png_encode(
                np.asarray(image),
                level=compression,
                strategy=png_strategy,
                filter=png_filter,
            )
        if png_encoder == "opencv":
            import cv2

            bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            success, encoded = cv2.imencode(
                ".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, compression]
            )
            if not success:
                raise RuntimeError("PNG encoding failed")
            return encoded.tobytes()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=compression, optimize=False)
        return buffer.getvalue()

    def write_record(index, actual, payload):
        from common import guard
        guard()
        member = tarfile.TarInfo(f"{view}/frame_{index:08d}.png")
        member.size = len(payload)
        data_offset = writer.offset + 512
        writer.addfile(member, io.BytesIO(payload))
        records[index] = (member.name, data_offset, len(payload), actual - offset)

    pending = deque()

    def drain_one():
        index, actual, future = pending.popleft()
        write_record(index, actual, future.result())

    encoding = (
        ThreadPoolExecutor(max_workers=png_threads)
        if png_threads > 1
        else nullcontext(None)
    )
    with encoding as encoder, av.open(str(path), **options) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = (
            decode_threads if decode_backend == "cpu" else 1
        )
        if decode_backend == "cpu" and decode_threads > 1:
            stream.codec_context.thread_type = "FRAME"
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * frame.time_base)
            while cursor < len(ordered) and ordered[cursor][1] <= timestamp:
                index, target = ordered[cursor]
                chosen = frame
                if previous is not None and abs(previous[0] - target) < abs(
                    timestamp - target
                ):
                    chosen = previous[1]
                actual = float(chosen.pts * chosen.time_base)
                if abs(actual - target) > tolerance:
                    raise ValueError(f"Video alignment error at {target}: {actual}")
                if resize_mode == "short_edge":
                    scale = size / min(chosen.width, chosen.height)
                    image = chosen.reformat(
                        width=max(size, round(chosen.width * scale)),
                        height=max(size, round(chosen.height * scale)),
                        format="rgb24",
                    ).to_image()
                elif resize_mode == "pad":
                    scale = size / max(chosen.width, chosen.height)
                    width = max(1, round(chosen.width * scale))
                    height = max(1, round(chosen.height * scale))
                    resized = chosen.reformat(
                        width=width, height=height, format="rgb24"
                    ).to_image()
                    image = Image.new("RGB", (size, size))
                    image.paste(resized, ((size - width) // 2, (size - height) // 2))
                else:
                    image = chosen.reformat(
                        width=size, height=size, format="rgb24"
                    ).to_image()
                if encoder is None:
                    write_record(index, actual, encode_png(image))
                else:
                    pending.append((index, actual, encoder.submit(encode_png, image)))
                    if len(pending) >= 2 * png_threads:
                        drain_one()
                cursor += 1
            if cursor == len(ordered):
                break
            previous = (timestamp, frame)
        while pending:
            drain_one()
    if cursor != len(ordered):
        raise ValueError("Video ends before required observation")
    return records


def process_candidate(package, key, output, config):
    started = time.monotonic()
    staging = output / ".staging" / f"{key}-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    try:
        info, times, actions, instructions, windows, videos, head_poses = (
            source_package(package, config, return_head=True)
        )
        if not windows:
            return {"status": "empty", "source": str(package)}
        destination = output / "packages" / key
        previous_rows = []
        if (destination / "result.json").exists():
            previous_rows = pq.read_table(destination / "samples.parquet").to_pylist()
            if [r["observation_row"] for r in previous_rows] == [w[0] for w in windows]:
                receipt = json.loads((destination / "result.json").read_text())
                receipt.update(split=split_for(package.name, config["val_fraction"]),
                               preprocessing_revision=config.get("preprocessing_revision", 2),
                               reused_images=receipt["images"])
                atomic_text(destination / "result.json", json.dumps(receipt))
                return receipt
        exported, bad_views, decode_fallbacks = {}, [], []
        reused_images = 0
        tar_path = staging / "images.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as writer:
            for view, video_key in enumerate(config["video_keys"]):
                if video_key not in videos:
                    continue
                video, offset = videos[video_key]
                checkpoint = writer.offset
                member_count = len(writer.members)
                try:
                    targets = {a: float(times[a] + offset) for a, *_ in windows}
                    reused = {}
                    if previous_rows:
                        with (destination / "images.tar").open("rb") as old_images:
                            for row in previous_rows:
                                anchor = row["observation_row"]
                                if anchor not in targets or video_key not in row["video_keys"]:
                                    continue
                                old_view = row["video_keys"].index(video_key)
                                old_images.seek(row["image_offsets"][old_view])
                                payload = old_images.read(row["image_lengths"][old_view])
                                if len(payload) != row["image_lengths"][old_view]:
                                    raise ValueError("Truncated existing PNG")
                                member = tarfile.TarInfo(row["image_paths"][old_view])
                                member.size = len(payload)
                                data_offset = writer.offset + 512
                                writer.addfile(member, io.BytesIO(payload))
                                reused[anchor] = (member.name, data_offset, len(payload),
                                                  row["image_timestamps"][old_view])
                    missing = {a: t for a, t in targets.items() if a not in reused}
                    newly_exported = pack_video(
                        video,
                        missing,
                        writer,
                        f"view_{view}",
                        config["image_size"],
                        config["png_compression"],
                        1.5 / info["fps"],
                        offset,
                        config.get("image_resize_mode", "stretch"),
                        config.get("decode_backend", "cpu"),
                        _DECODE_DEVICE
                        if _DECODE_DEVICE is not None
                        else config.get("decode_devices", [0])[0],
                        decode_fallbacks,
                        config.get("png_threads", 1),
                        config.get("png_encoder", "pillow"),
                        config.get("decode_threads", 1),
                        config.get("png_strategy", 0),
                        config.get("png_filter"),
                    ) if missing else {}
                    exported[video_key] = {**reused, **newly_exported}
                    reused_images += len(reused)
                except (av.error.FFmpegError, ValueError, OSError) as exc:
                    # Roll back partial view; no orphan PNGs consume disk.
                    writer.fileobj.seek(checkpoint)
                    writer.fileobj.truncate()
                    writer.offset = checkpoint
                    del writer.members[member_count:]
                    bad_views.append({"view": video_key, "error": str(exc)})
                # tarfile need not retain a TarInfo object per image.
                writer.members.clear()
        if len(exported) < config["min_views"]:
            raise ValueError(f"Too few readable views: {bad_views}")
        used = np.unique(
            np.concatenate([np.r_[a, target] for a, target, *_ in windows])
        )
        remap = {int(row): i for i, row in enumerate(used)}
        compact = actions[used].astype(np.float32, copy=False)
        prefix = Path("packages") / key
        rows = []
        action_scale = np.full(126, 1e-5)
        state_scale = initial_state_scale(config.get("include_head_pose", False))
        materialized = []
        for sample_index, (anchor, targets, lo, hi, subtask) in enumerate(windows):
            delta, state, _ = encode_window(actions[anchor], actions[targets])
            if head_poses is not None:
                state = append_head_pose(state, head_poses[anchor])
            action_scale = np.maximum(action_scale, np.max(np.abs(delta), axis=0))
            state_scale = np.maximum(state_scale, np.abs(state))
            if config["action_storage"] == "delta":
                materialized.append(delta.astype(np.float32))
            keys = [k for k in config["video_keys"] if k in exported]
            records = [exported[k][anchor] for k in keys]
            rows.append(
                {
                    "representation": REPRESENTATION,
                    **(
                        {"head_pose": head_poses[anchor].tolist()}
                        if head_poses is not None
                        else {}
                    ),
                    "source_package": str(package),
                    "source_fps": float(info["fps"]),
                    "timestamp": float(times[anchor]),
                    "observation_row": anchor,
                    "instruction": instructions[int(targets[0])],
                    "subtask": subtask,
                    "image_paths": [item[0] for item in records],
                    "image_archive": str(prefix / "images.tar"),
                    "image_offsets": [item[1] for item in records],
                    "image_lengths": [item[2] for item in records],
                    "image_timestamps": [item[3] for item in records],
                    "video_keys": keys,
                    "action_path": str(prefix / "actions.npz"),
                    "action_indices": [remap[int(i)] for i in targets],
                    "state_index": remap[int(anchor)],
                    "action_timestamps": times[targets].tolist(),
                    "valid_context_start_row": lo,
                    "valid_context_end_row": hi,
                    "delta_index": sample_index
                    if config["action_storage"] == "delta"
                    else -1,
                }
            )
        archive = {"actions": compact, "source_rows": used, "timestamps": times[used]}
        if materialized:
            archive["deltas"] = np.stack(materialized)
        np.savez_compressed(staging / "actions.npz", **archive)
        pq.write_table(
            pa.Table.from_pylist(rows), staging / "samples.parquet", compression="zstd"
        )
        receipt = {
            "status": "success",
            "preprocessing_revision": config.get("preprocessing_revision", 2),
            "reused_images": reused_images,
            "key": key,
            "source": str(package),
            "samples": len(rows),
            "source_seconds": float(times[-1] - times[0] + 1 / info["fps"]),
            "images": sum(len(view) for view in exported.values()),
            "split": split_for(package.name, config["val_fraction"]),
            "action_scale": action_scale.tolist(),
            "state_scale": state_scale.tolist(),
            "bad_views": bad_views,
            "decode_backend": config.get("decode_backend", "cpu"),
            "decode_fallbacks": decode_fallbacks,
            "elapsed_seconds": time.monotonic() - started,
            "bytes": sum(p.stat().st_size for p in staging.iterdir()),
        }
        (staging / "result.json").write_text(json.dumps(receipt))
        destination = output / prefix
        if destination.exists():
            backup = output / ".upgrade-backup" / key
            backup.parent.mkdir(exist_ok=True)
            os.replace(destination, backup)
            try:
                os.replace(staging, destination)
            except BaseException:
                os.replace(backup, destination)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(staging, destination)
        return receipt
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def process_job(key, candidates, output, config):
    """Fallback across duplicates when an earlier downloaded copy is incomplete."""
    errors, empty = [], True
    for source in candidates:
        try:
            result = process_candidate(Path(source), key, Path(output), config)
            if result["status"] == "success":
                result["fallback_errors"] = errors
                return result
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            av.error.FFmpegError,
        ) as exc:
            empty = False
            errors.append({"source": source, "error": str(exc)})
    return {"status": "empty" if empty else "failed", "errors": errors}


def publish_index(db, output, config):
    """Stream compact shard manifests and merge TRAIN-only worker maxima."""
    scales = (
        np.full(126, 1e-5),
        initial_state_scale(config.get("include_head_pose", False)),
    )
    counts = {
        "success": 0,
        "samples": 0,
        "images": 0,
        "bytes": 0,
        "train_windows": 0,
        "source_seconds": 0.0,
    }
    temporary = {s: (output / f"{s}.jsonl.tmp").open("w") for s in ("train", "val")}
    try:
        for (key,) in db.execute(
            "SELECT key FROM jobs WHERE status='success' ORDER BY key"
        ):
            receipt = json.loads(
                (output / "packages" / key / "result.json").read_text()
            )
            split = split_for(Path(receipt["source"]).name, config["val_fraction"])
            temporary[split].write(
                json.dumps(
                    {
                        "shard": f"packages/{key}/samples.parquet",
                        "length": receipt["samples"],
                    }
                )
                + "\n"
            )
            for name in ("samples", "images", "bytes"):
                counts[name] += receipt[name]
            counts["success"] += 1
            counts["source_seconds"] += receipt.get("source_seconds", 0.0)
            if split == "train":
                scales = (
                    np.maximum(scales[0], receipt["action_scale"]),
                    np.maximum(scales[1], receipt["state_scale"]),
                )
                counts["train_windows"] += receipt["samples"]
    finally:
        for handle in temporary.values():
            handle.close()
    if not counts["train_windows"]:
        raise ValueError(
            "No train windows; inspect progress.sqlite/errors.jsonl and retry incomplete downloads"
        )
    atomic_text(
        output / "normalization.json",
        json.dumps(
            {
                "representation": REPRESENTATION,
                "fields": config["action_fields"],
                "action_scale": (scales[0] * (1 + 1e-6)).tolist(),
                "state_scale": scales[1].tolist(),
                "state_representation": HEAD_STATE_REPRESENTATION
                if config.get("include_head_pose")
                else "hand135",
                "fit_split": "train",
                "train_windows": counts["train_windows"],
                "scale_method": "maximum_absolute_over_all_train_windows",
                "action_clipping": True,
                "state_clipping": False,
            },
            indent=2,
        ),
    )
    for split in temporary:
        os.replace(output / f"{split}.jsonl.tmp", output / f"{split}.jsonl")
    counts["source_hours"] = counts["source_seconds"] / 3600
    counts["effective_hours"] = counts["samples"] / config["image_fps"] / 3600
    counts["statuses"] = dict(
        db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status")
    )
    counts["duplicate_source_copies"] = (
        db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        - db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    )
    with (output / "errors.jsonl.tmp").open("w") as handle:
        for key, status, result in db.execute(
            "SELECT key,status,result FROM jobs WHERE status != 'success'"
        ):
            handle.write(
                json.dumps(
                    {"key": key, "status": status, "result": json.loads(result or "{}")}
                )
                + "\n"
            )
    os.replace(output / "errors.jsonl.tmp", output / "errors.jsonl")
    atomic_text(output / "report.json", json.dumps(counts, indent=2))
    return counts


def run(
    config,
    roots,
    output,
    workers=8,
    limit=None,
    retry_failed=True,
    target_hours=None,
    hours_basis="source",
):
    if target_hours is not None and target_hours <= 0:
        raise ValueError("target_hours must be positive")
    if hours_basis not in ("source", "effective"):
        raise ValueError("Unknown hours basis")
    config = dict(config)
    config.setdefault("allow_missing_subtask", True)
    config.setdefault("preprocessing_revision", 2)
    output = Path(output).resolve()
    roots = [str(Path(root).resolve()) for root in roots]
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("workers and limit must be positive")
    if config.get("representation") != REPRESENTATION or config["action_fields"] != [
        "left_hand/world_tracks",
        "right_hand/world_tracks",
    ]:
        raise ValueError(
            "This extractor requires the approved bimanual fixed-wrist representation"
        )
    if config["action_frames"] != 32 or config["action_frame_basis"] != "source":
        raise ValueError("This extractor requires 32 native-rate target frames")
    if not 0 <= config["png_compression"] <= 9:
        raise ValueError("PNG compression must be in 0..9")
    if config.get("png_encoder", "pillow") not in ("pillow", "opencv", "imagecodecs"):
        raise ValueError("Unknown PNG encoder")
    if config.get("png_encoder") in ("opencv", "imagecodecs"):
        import importlib.util

        module = "cv2" if config["png_encoder"] == "opencv" else "imagecodecs"
        if importlib.util.find_spec(module) is None:
            raise ValueError(
                f"Install the fast-extract extra for {module} PNG encoding"
            )
    if config.get("decode_threads", 1) < 1:
        raise ValueError("decode_threads must be positive")
    if config.get("png_threads", 1) < 1:
        raise ValueError("png_threads must be positive")
    if config.get("decode_backend", "cpu") == "cuda" and workers > 4 * len(
        config.get("decode_devices", [0])
    ):
        raise ValueError(
            "Use at most 4 CUDA workers per device to bound decoder contexts"
        )
    if config.get("decode_backend", "cpu") not in ("cpu", "cuda"):
        raise ValueError("Unknown decode backend")
    if not config.get("decode_devices", [0]):
        raise ValueError("decode_devices must be nonempty")
    if config.get("image_resize_mode", "stretch") not in (
        "stretch",
        "pad",
        "short_edge",
    ):
        raise ValueError("Unknown image resize mode")
    if config["action_storage"] not in ("compact", "delta"):
        raise ValueError("Unknown action storage")
    for root in roots:
        if not Path(root).is_dir():
            raise ValueError(f"Missing input root: {root}")
        if output == Path(root) or Path(root) in output.parents:
            raise ValueError("Output must be outside input roots")
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        runtime_keys = {
            "decode_backend",
            "decode_devices",
            "png_threads",
            "png_encoder",
            "png_compression",
            "decode_threads",
            "png_strategy",
            "png_filter",
            "min_free_bytes",
        }
        identity = {
            k: v
            for k, v in config.items()
            if k not in runtime_keys
            and k
            not in (
                "root",
                "output",
                "stats_max_rows",
                "stats_rows_per_episode",
                "jpeg_quality",
            )
        }
        identity.update(format_version=VERSION, roots=roots)
        metadata = output / "parallel_config.json"
        if metadata.exists():
            previous = {
                k: v
                for k, v in json.loads(metadata.read_text()).items()
                if k not in runtime_keys
            }
            upgrade_keys = {"allow_missing_subtask", "preprocessing_revision"}
            legacy_upgrade = (
                previous.get("preprocessing_revision", 1) == 1
                and identity.get("preprocessing_revision") == 2
                and identity.get("allow_missing_subtask") is True
                and {k: v for k, v in previous.items() if k not in upgrade_keys}
                == {k: v for k, v in identity.items() if k not in upgrade_keys}
            )
            if previous != identity and not legacy_upgrade:
                raise ValueError(
                    "Output configuration differs; choose a new output directory"
                )
        if not metadata.exists() and any(
            (output / name).exists()
            for name in ("train.jsonl", "normalization.json", "packages")
        ):
            raise ValueError("Output is not a parallel dataset; choose a new directory")
        atomic_text(metadata, json.dumps(identity, indent=2))
        atomic_text(
            output / "execution_config.json",
            json.dumps(
                {
                    "config": config,
                    "workers": workers,
                    "target_hours": target_hours,
                    "hours_basis": hours_basis,
                },
                indent=2,
            ),
        )
        (output / "packages").mkdir(exist_ok=True)
        (output / ".staging").mkdir(exist_ok=True)
        backup_root = output / ".upgrade-backup"
        if backup_root.exists():
            for backup in backup_root.iterdir():
                destination = output / "packages" / backup.name
                if not destination.exists():
                    os.replace(backup, destination)
                else:
                    shutil.rmtree(backup)
        # Lock guarantees these are leftovers of an interrupted run, not live workers.
        for path in (output / ".staging").iterdir():
            if path.is_dir():
                shutil.rmtree(path)
        db = sqlite3.connect(output / "progress.sqlite")
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs(key TEXT PRIMARY KEY,name TEXT UNIQUE,status TEXT,result TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status,key)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS sources(key TEXT,path TEXT UNIQUE,PRIMARY KEY(key,path))"
            )
            discovered = 0
            discovery_started = discovery_last = time.monotonic()
            for package in package_directories(roots):
                key = hashlib.sha256(package.name.encode()).hexdigest()[:24]
                db.execute(
                    "INSERT OR IGNORE INTO jobs VALUES(?,?,'pending',NULL)",
                    (key, package.name),
                )
                db.execute(
                    "INSERT OR IGNORE INTO sources VALUES(?,?)", (key, str(package))
                )
                discovered += 1
                if discovered % 1000 == 0:
                    db.commit()
                    if time.monotonic() - discovery_last >= 30:
                        print(
                            json.dumps(
                                {
                                    "discovering_source_copies": discovered,
                                    "elapsed_seconds": round(
                                        time.monotonic() - discovery_started
                                    ),
                                }
                            ),
                            flush=True,
                        )
                        discovery_last = time.monotonic()
                if limit is not None and discovered >= limit:
                    break
            db.commit()
            # A revision-1 receipt is preserved but must be checked for added
            # unlabelled windows before it can count as a revision-2 success.
            for key, status, saved_result in db.execute("SELECT key,status,result FROM jobs ORDER BY key"):
                if status == "success" and saved_result and json.loads(saved_result).get("preprocessing_revision", 1) != config["preprocessing_revision"]:
                    db.execute("UPDATE jobs SET status='pending' WHERE key=?", (key,))
                    continue
                receipt_path = output / "packages" / key / "result.json"
                if receipt_path.exists():
                    result = json.loads(receipt_path.read_text())
                    current = result.get("preprocessing_revision", 1) == config["preprocessing_revision"]
                    db.execute(
                        "UPDATE jobs SET status=?,result=? WHERE key=?",
                        ("success" if current else "pending", json.dumps(result), key),
                    )
                elif status == "success":
                    db.execute("UPDATE jobs SET status='pending' WHERE key=?", (key,))
            if retry_failed:
                db.execute(
                    "UPDATE jobs SET status='pending' WHERE status IN ('failed','empty','running')"
                )
            else:
                db.execute("UPDATE jobs SET status='pending' WHERE status='running'")
            db.commit()
            print(
                json.dumps(
                    {
                        "discovered_source_copies": discovered,
                        "workers": workers,
                        "output": str(output),
                    }
                ),
                flush=True,
            )
            pending = {}
            successful_samples = successful_source_seconds = successful_packages = (
                output_bytes
            ) = 0
            for (result_text,) in db.execute(
                "SELECT result FROM jobs WHERE status='success'"
            ):
                receipt = json.loads(result_text)
                successful_samples += receipt["samples"]
                successful_source_seconds += receipt.get("source_seconds", 0.0)
                successful_packages += 1
                output_bytes += receipt.get("bytes", 0)

            def reached_target():
                seconds = (
                    successful_source_seconds
                    if hours_basis == "source"
                    else successful_samples / config["image_fps"]
                )
                return target_hours is not None and seconds >= target_hours * 3600

            def snapshot():
                return {
                    "successful_packages": successful_packages,
                    "samples": successful_samples,
                    "source_hours": successful_source_seconds / 3600,
                    "effective_hours": successful_samples / config["image_fps"] / 3600,
                    "bytes": output_bytes,
                    "target_hours": target_hours,
                    "hours_basis": hours_basis,
                }

            finished = 0
            started = last = time.monotonic()
            # fork-free spawn avoids inherited FFmpeg/Arrow native thread state.
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker,
                initargs=(
                    config.get("decode_devices", [0]),
                    config.get("png_encoder", "pillow"),
                ),
            ) as pool:
                while True:
                    if shutil.disk_usage(output).free < config.get("min_free_bytes", 0):
                        atomic_text(
                            output / "STOP",
                            "Insufficient disk reserve; remove STOP after freeing storage to resume.\n",
                        )
                    slots = (
                        0
                        if reached_target() or (output / "STOP").exists()
                        else 2 * workers - len(pending)
                    )
                    jobs = (
                        db.execute(
                            "SELECT key FROM jobs WHERE status='pending' ORDER BY key LIMIT ?",
                            (slots,),
                        ).fetchall()
                        if slots
                        else []
                    )
                    for (key,) in jobs:
                        candidates = [
                            r[0]
                            for r in db.execute(
                                "SELECT path FROM sources WHERE key=? ORDER BY rowid",
                                (key,),
                            )
                        ]
                        future = pool.submit(
                            process_job, key, candidates, str(output), config
                        )
                        pending[future] = key
                        db.execute(
                            "UPDATE jobs SET status='running' WHERE key=?", (key,)
                        )
                    db.commit()
                    if not pending:
                        break
                    completed, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for future in completed:
                        key = pending.pop(future)
                        result = (
                            future.result()
                        )  # programming errors stop run, never silently omit data
                        db.execute(
                            "UPDATE jobs SET status=?,result=? WHERE key=?",
                            (result["status"], json.dumps(result), key),
                        )
                        finished += 1
                        if result["status"] == "success":
                            successful_samples += result["samples"]
                            successful_source_seconds += result.get(
                                "source_seconds", 0.0
                            )
                            successful_packages += 1
                            output_bytes += result["bytes"]
                    db.commit()
                    if time.monotonic() - last >= 30:
                        print(
                            json.dumps(
                                {
                                    **snapshot(),
                                    "finished_this_run": finished,
                                    "in_flight": len(pending),
                                    "elapsed_seconds": round(
                                        time.monotonic() - started
                                    ),
                                }
                            ),
                            flush=True,
                        )
                        atomic_text(
                            output / "live_progress.json",
                            json.dumps(snapshot(), indent=2),
                        )
                        last = time.monotonic()
            report = publish_index(db, output, config)
            report["elapsed_seconds"] = round(time.monotonic() - started, 2)
            report.update(
                target_hours=target_hours,
                hours_basis=hours_basis,
                target_reached=reached_target(),
                stopped_by_request=(output / "STOP").exists(),
            )
            atomic_text(output / "report.json", json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
            return report
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--root", action="append", help="Repeat for multiple roots; recursive discovery"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-hours", type=float)
    parser.add_argument(
        "--hours-basis", choices=["source", "effective"], default="source"
    )
    parser.add_argument(
        "--limit", type=int, help="Limit discovered source copies for a trial"
    )
    parser.add_argument("--png-compression", type=int, default=None)
    parser.add_argument(
        "--action-storage", choices=["compact", "delta"], default="compact"
    )
    parser.add_argument(
        "--skip-failed", action="store_true", help="Do not retry empty/failed packages"
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config.update(
        image_format="png",
        png_compression=args.png_compression
        if args.png_compression is not None
        else config.get("png_compression", 3),
        action_storage=args.action_storage,
    )
    run(
        config,
        args.root or config.get("roots", [config["root"]]),
        args.output,
        args.workers,
        args.limit,
        not args.skip_failed,
        args.target_hours,
        args.hours_basis,
    )


if __name__ == "__main__":
    main()
