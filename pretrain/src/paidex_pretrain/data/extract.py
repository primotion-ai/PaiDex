"""Standalone 5fps image/action extraction with strict bimanual valid windows.

Only selected JPEG observations and the action rows used by selected samples
are saved. Source videos and unselected annotation records are never copied.
"""

import argparse
import json
import os
import shutil
from pathlib import Path
import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from .prepare import action_arrays, split_for
from .hand_frame import (
    REPRESENTATION,
    encode_window,
    hand_frames,
    append_head_pose,
    initial_state_scale,
    HEAD_STATE_REPRESENTATION,
)


def select_windows(timestamps, frame_indices, complete, instructions, fps, config):
    """Return (observation row, target rows, context bounds) with no padding."""
    if config["action_frame_basis"] not in ("source", "sampled"):
        raise ValueError("Unknown action_frame_basis")
    if fps <= 0 or config["image_fps"] <= 0:
        raise ValueError("Frame rates must be positive")
    if fps < config["image_fps"]:
        raise ValueError("Requested image fps exceeds source fps")
    frame_step = (
        1 if config["action_frame_basis"] == "source" else fps / config["image_fps"]
    )
    if abs(frame_step - round(frame_step)) > 1e-6:
        raise ValueError(
            "sampled action mode requires an integer source/image fps ratio"
        )
    step = int(round(frame_step))
    horizon = config["action_frames"]
    before, after = config["context_before"], config["context_after"]
    if horizon < 1 or before < 1 or after < 0:
        raise ValueError("Action and before counts must be positive; after may be zero")
    bad = np.r_[0, np.cumsum(~np.asarray(complete, dtype=bool))]
    # A discontinuity between adjacent raw frames invalidates windows spanning that edge.
    continuous = (np.diff(frame_indices) == 1) & (
        np.abs(np.diff(timestamps) - 1 / fps) < 0.25 / fps
    )
    breaks = np.r_[0, np.cumsum(~continuous)]
    grid = np.arange(timestamps[0], timestamps[-1] + 1e-8, 1 / config["image_fps"])
    # Use the nearest source frame on the fixed 5fps clock, never index rounding drift.
    pos = np.searchsorted(timestamps, grid)
    pos = np.clip(pos, 0, len(timestamps) - 1)
    prev = np.maximum(pos - 1, 0)
    pos = np.where(
        np.abs(timestamps[prev] - grid) < np.abs(timestamps[pos] - grid), prev, pos
    )
    result = []
    for anchor in np.unique(pos):
        start = anchor + step
        lo = anchor - (before - 1) * step
        hi = anchor + (horizon + after) * step
        if lo < 0 or hi >= len(timestamps):
            continue
        if bad[hi + 1] - bad[lo] or breaks[hi] - breaks[lo]:
            continue
        target = np.arange(start, anchor + (horizon + 1) * step, step)
        text = [instructions[i] for i in target]
        if not text or not text[0] or any(v != text[0] for v in text):
            continue
        result.append((int(anchor), target, int(lo), int(hi)))
    return result


def decode_selected(
    path, targets, output, size, quality, tolerance, image_format="jpg"
):
    """Decode one video sequentially once, exporting only requested frames."""
    output.mkdir(parents=True, exist_ok=True)
    ordered = sorted(targets.items(), key=lambda kv: kv[1])
    cursor = 0
    previous = None
    written = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            time = float(frame.pts * frame.time_base)
            while cursor < len(ordered) and ordered[cursor][1] <= time:
                index, target = ordered[cursor]
                chosen = frame
                if previous is not None and abs(previous[0] - target) < abs(
                    time - target
                ):
                    chosen = previous[1]
                delta = abs(float(chosen.pts * chosen.time_base) - target)
                if delta > tolerance:
                    raise ValueError(
                        f"Video misaligned at {target}s: nearest frame {delta}s away"
                    )
                destination = output / f"frame_{index:08d}.{image_format}"
                chosen.to_image().resize((size, size)).save(
                    destination,
                    **({"quality": quality} if image_format == "jpg" else {}),
                )
                written[index] = destination
                cursor += 1
            if cursor == len(ordered):
                break
            previous = (time, frame)
    if cursor != len(ordered):
        raise ValueError("Video ends before selected observation frame")
    return written


def source_package(package, config, return_head=False):
    info = json.loads((package / "meta/info.json").read_text())
    episodes = pq.read_table(package / "meta/episodes.parquet").to_pylist()
    annotation_path = package / "meta/custom_annotation.json"
    annotation = (json.loads(annotation_path.read_text())["episodes"]
                  if annotation_path.exists() else [{"spans": []}])
    if len(episodes) != 1 or len(annotation) != 1:
        raise ValueError("Ambiguous multi-episode annotation mapping")
    ep = episodes[0]
    task_map = {
        int(r["task_index"]): r["task"].strip() if isinstance(r["task"], str) else ""
        for r in pq.read_table(package / "meta/tasks.parquet").to_pylist()
    }
    path = package / info["data_path"].format(
        chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
    )
    columns = list(
        dict.fromkeys(
            [
                "episode_index",
                "frame_index",
                "timestamp",
                "task_index",
                *config["action_fields"],
                *config["validity_fields"].values(),
                *(
                    ["head/pose", "head/valid"]
                    if config.get("include_head_pose")
                    else []
                ),
            ]
        )
    )
    table = pq.read_table(path, columns=columns)
    table = table.filter(pc.equal(table["episode_index"], ep["episode_index"]))
    if not len(table):
        raise ValueError("Empty episode")
    times = np.asarray(table["timestamp"].to_pylist(), dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotonic episode timestamps")
    actions, masks = action_arrays(
        table, config["action_fields"], config["validity_fields"]
    )
    # Both hand annotations, all configured coordinates, and validity flags must be present.
    complete = masks.all(-1)
    instruction = [task_map.get(int(v), "") for v in table["task_index"].to_pylist()]
    spans = annotation[0].get("spans", [])

    def subtask(time):
        found = [
            s["label"].strip()
            for s in spans
            if isinstance(s.get("label"), str)
            and s["start_time"] <= time < s["end_time"]
            and s["label"].strip()
        ]
        return found[0] if len(found) == 1 else None

    candidates = select_windows(
        times,
        np.asarray(table["frame_index"].to_pylist()),
        complete,
        instruction,
        info["fps"],
        config,
    )
    windows = [
        (a, target, lo, hi, subtask(times[a]))
        for a, target, lo, hi in candidates
        if config.get("allow_missing_subtask", True) or subtask(times[a])
    ]
    if config.get("representation") == REPRESENTATION:
        valid_windows = []
        for window in windows:
            try:
                hand_frames(actions[window[0]])
            except ValueError:
                continue
            valid_windows.append(window)
        windows = valid_windows
    head_poses = None
    if config.get("include_head_pose"):
        head_poses = np.asarray(table["head/pose"].to_pylist(), dtype=float)
        head_valid = np.asarray(table["head/valid"].to_pylist(), dtype=bool)
        filtered = []
        for window in windows:
            anchor = window[0]
            if not head_valid[anchor]:
                continue
            try:
                append_head_pose(np.empty(0), head_poses[anchor])
            except ValueError:
                continue
            filtered.append(window)
        windows = filtered
    videos = {}
    for key in config["video_keys"]:
        video = package / info["video_path"].format(
            video_key=key,
            chunk_index=ep[f"videos/{key}/chunk_index"],
            file_index=ep[f"videos/{key}/file_index"],
        )
        if video.is_file():
            videos[key] = (video, float(ep.get(f"videos/{key}/from_timestamp", 0)))
    result = (info, times, actions, instruction, windows, videos)
    return (*result, head_poses) if return_head else result


def extract(config, limit=None):
    is_delta = config.get("representation") == REPRESENTATION
    image_format = config.get("image_format", "jpg")
    if image_format not in ("jpg", "png"):
        raise ValueError("Unsupported image format")
    action_scale = np.full(126, 1e-5)
    state_scale = initial_state_scale(config.get("include_head_pose", False))
    train_windows = 0
    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("images", "actions", "samples"):
        (output / directory).mkdir(exist_ok=True)
    counters = {
        "examined": 0,
        "accepted_packages": 0,
        "samples": 0,
        "rejected_packages": 0,
        "no_valid_windows": 0,
        "bad_views": 0,
    }
    errors = []
    rng = np.random.default_rng(config.get("seed", 42))
    cap = config.get("stats_max_rows", 100000)
    reservoir = None
    seen = kept = 0
    if cap < 1:
        raise ValueError("stats_max_rows must be positive")
    handles = {s: (output / f"{s}.jsonl").open("w") for s in ("train", "val")}
    try:
        for entry in os.scandir(config["root"]):
            if not entry.is_dir():
                continue
            if limit is not None and counters["examined"] >= limit:
                break
            counters["examined"] += 1
            package = Path(entry.path)
            staging = output / ".staging" / entry.name
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True)
            try:
                info, times, actions, instruction, windows, videos, head_poses = (
                    source_package(package, config, return_head=True)
                )
                if not windows:
                    counters["no_valid_windows"] += 1
                    continue
                exported = {}
                for key, (video, offset) in videos.items():
                    try:
                        exported[key] = decode_selected(
                            video,
                            {a: times[a] + offset for a, _, _, _, _ in windows},
                            staging / key,
                            config["image_size"],
                            config.get("jpeg_quality", 95),
                            1.5 / info["fps"],
                            image_format,
                        )
                    except (av.error.FFmpegError, ValueError, OSError):
                        counters["bad_views"] += 1
                if len(exported) < config.get("min_views", 1):
                    raise ValueError("Too few fully readable video views")
                destination = output / "images" / entry.name
                if destination.exists():
                    shutil.rmtree(destination)
                # Keep only successful views (failed decode can leave incomplete JPEGs).
                for key in videos:
                    if key not in exported and (staging / key).exists():
                        shutil.rmtree(staging / key)
                staging.rename(destination)
                used = sorted(
                    {int(i) for a, target, _, _, _ in windows for i in [a, *target]}
                )
                remap = {row: i for i, row in enumerate(used)}
                action_file = output / "actions" / f"{entry.name}.npz"
                np.savez_compressed(
                    action_file,
                    actions=actions[used],
                    source_rows=np.asarray(used),
                    timestamps=times[used],
                )
                rows = []
                for anchor, target, lo, hi, label in windows:
                    rows.append(
                        {
                            "representation": REPRESENTATION
                            if is_delta
                            else "absolute_world",
                            **(
                                {"head_pose": head_poses[anchor].tolist()}
                                if head_poses is not None
                                else {}
                            ),
                            "source_package": str(package),
                            "source_fps": float(info["fps"]),
                            "timestamp": float(times[anchor]),
                            "observation_row": anchor,
                            "instruction": instruction[int(target[0])],
                            "subtask": label,
                            "image_paths": [
                                str(
                                    (
                                        destination
                                        / key
                                        / f"frame_{anchor:08d}.{image_format}"
                                    ).relative_to(output)
                                )
                                for key in config["video_keys"]
                                if key in exported
                            ],
                            "video_keys": [
                                key for key in config["video_keys"] if key in exported
                            ],
                            "action_path": str(action_file.relative_to(output)),
                            "action_indices": [remap[int(i)] for i in target],
                            "state_index": remap[anchor],
                            "action_timestamps": times[target].tolist(),
                            "valid_context_start_row": lo,
                            "valid_context_end_row": hi,
                        }
                    )
                shard = output / "samples" / f"{entry.name}.parquet"
                pq.write_table(pa.Table.from_pylist(rows), shard, compression="zstd")
                split = split_for(entry.name, config.get("val_fraction", 0.05))
                handles[split].write(
                    json.dumps(
                        {"shard": str(shard.relative_to(output)), "length": len(rows)}
                    )
                    + "\n"
                )
                counters["accepted_packages"] += 1
                counters["samples"] += len(rows)
                if split == "train" and is_delta:
                    for anchor, target, _, _, _ in windows:
                        delta, state, _ = encode_window(
                            actions[anchor], actions[target]
                        )
                        if head_poses is not None:
                            state = append_head_pose(state, head_poses[anchor])
                        action_scale = np.maximum(
                            action_scale, np.max(np.abs(delta), axis=0)
                        )
                        state_scale = np.maximum(state_scale, np.abs(state))
                        train_windows += 1
                if split == "train" and not is_delta:
                    target_rows = sorted(
                        {int(i) for _, target, _, _, _ in windows for i in target}
                    )
                    chosen = rng.choice(
                        target_rows,
                        min(len(target_rows), config.get("stats_rows_per_episode", 32)),
                        replace=False,
                    )
                    if reservoir is None:
                        reservoir = np.empty((cap, actions.shape[-1]), dtype=np.float32)
                    for row in chosen:
                        seen += 1
                        if kept < cap:
                            slot = kept
                            kept += 1
                        else:
                            slot = int(rng.integers(0, seen))
                            if slot >= cap:
                                continue
                        reservoir[slot] = actions[row]
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                av.error.FFmpegError,
            ) as exc:
                counters["rejected_packages"] += 1
                if len(errors) < 100:
                    errors.append({"package": str(package), "error": str(exc)})
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    finally:
        for handle in handles.values():
            handle.close()
    if not kept and not train_windows:
        raise ValueError("No complete train windows; cannot fit normalization")
    if is_delta:
        stats = {
            "representation": REPRESENTATION,
            "action_scale": (action_scale * (1 + 1e-6)).tolist(),
            "state_scale": state_scale.tolist(),
            "state_representation": HEAD_STATE_REPRESENTATION
            if config.get("include_head_pose")
            else "hand135",
            "fields": config["action_fields"],
            "fit_split": "train",
            "train_windows": train_windows,
            "scale_method": "maximum_absolute_over_all_train_windows",
            "action_clipping": True,
            "state_clipping": False,
        }
    else:
        low, high = np.quantile(reservoir[:kept], [0.01, 0.99], axis=0)
        high = np.maximum(high, low + 1e-5)
        stats = {
            "low": low.tolist(),
            "high": high.tolist(),
            "fields": config["action_fields"],
            "fit_split": "train",
            "sample_rows": kept,
            "candidate_rows": seen,
            "seed": config.get("seed", 42),
        }
    (output / "normalization.json").write_text(json.dumps(stats, indent=2))
    (output / "dataset_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "report.json").write_text(
        json.dumps({"counts": counters, "errors": errors}, indent=2)
    )
    return counters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.output:
        config["output"] = args.output
    print(extract(config, args.limit))


if __name__ == "__main__":
    main()
