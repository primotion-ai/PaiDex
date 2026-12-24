"""Read-only source ingestion: compact per-episode manifests and train-only stats."""

import av
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import yaml


def split_for(name, fraction=0.05):
    # Keep every task/window from the same recorded session in one split.
    group = ("session_" + name.split("_")[1]) if name.startswith("session_") else name.split("_task_")[0]
    value = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 2**32
    return "val" if value < fraction else "train"


def action_arrays(table, fields, validity):
    arrays, masks = [], []
    for field in fields:
        values = np.asarray(table[field].to_pylist(), dtype=np.float32).reshape(
            len(table), -1
        )
        valid = np.isfinite(values)
        key = validity.get(field)
        if key:
            valid &= np.asarray(table[key].to_pylist(), dtype=bool)[:, None]
        arrays.append(np.where(valid, values, 0))
        masks.append(valid)
    return np.concatenate(arrays, -1), np.concatenate(masks, -1)


def prepare(config, output, limit=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counters = {
        "examined": 0,
        "accepted": 0,
        "missing_video": 0,
        "invalid_metadata": 0,
        "invalid_video": 0,
    }
    errors = []
    reservoir_values = reservoir_masks = None
    seen_rows = kept_rows = 0
    max_rows = config.get("stats_max_rows", 100000)
    if max_rows < 1:
        raise ValueError("stats_max_rows must be positive")
    rng = np.random.default_rng(config.get("seed", 42))
    handles = {s: (output / f"{s}.jsonl").open("w") for s in ("train", "val")}
    try:
        for entry in os.scandir(config["root"]):
            if not entry.is_dir():
                continue
            if limit is not None and counters["examined"] >= limit:
                break
            counters["examined"] += 1
            p = Path(entry.path)
            try:
                info = json.loads((p / "meta/info.json").read_text())
                annotation_path = p / "meta/custom_annotation.json"
                annotation = (json.loads(annotation_path.read_text())["episodes"]
                              if annotation_path.exists() else [{"spans": []}])
                episodes = pq.read_table(p / "meta/episodes.parquet").to_pylist()
                tasks = {
                    int(r["task_index"]): r["task"]
                    for r in pq.read_table(p / "meta/tasks.parquet").to_pylist()
                }
                split = split_for(entry.name, config.get("val_fraction", 0.05))
                for ep in episodes:
                    idx = int(ep["episode_index"])
                    # Provided dataset uses one episode per package with an external annotation ID.
                    if len(episodes) != 1 or len(annotation) != 1:
                        raise ValueError(
                            "Multiple-episode annotation mapping needs explicit IDs; refusing ambiguous alignment"
                        )
                    data = p / info["data_path"].format(
                        chunk_index=ep["data/chunk_index"],
                        file_index=ep["data/file_index"],
                    )
                    videos = {}
                    for key in config["video_keys"]:
                        path = p / info["video_path"].format(
                            video_key=key,
                            chunk_index=ep[f"videos/{key}/chunk_index"],
                            file_index=ep[f"videos/{key}/file_index"],
                        )
                        if path.is_file():
                            try:
                                with av.open(str(path)) as container:
                                    stream = container.streams.video[0]
                                    if next(container.decode(stream), None) is None:
                                        raise ValueError(
                                            "Video has no decodable frames"
                                        )
                                    duration = (
                                        float(stream.duration * stream.time_base)
                                        if stream.duration is not None
                                        else None
                                    )
                                videos[key] = {
                                    "path": str(path),
                                    "offset": ep.get(
                                        f"videos/{key}/from_timestamp", 0.0
                                    ),
                                    "duration": duration,
                                }
                            except (av.error.FFmpegError, ValueError, IndexError):
                                counters["invalid_video"] += 1
                    if len(videos) < config.get("min_views", 1):
                        counters["missing_video"] += 1
                        continue
                    columns = list(
                        dict.fromkeys(
                            [
                                "episode_index",
                                "timestamp",
                                "task_index",
                                *config["action_fields"],
                                *config["validity_fields"].values(),
                            ]
                        )
                    )
                    table = pq.read_table(data, columns=columns)
                    table = table.filter(pc.equal(table["episode_index"], idx))
                    timestamps = np.asarray(table["timestamp"].to_pylist())
                    if not len(table) or np.any(np.diff(timestamps) <= 0):
                        raise ValueError("Empty or nonmonotonic episode timestamps")
                    videos = {
                        k: v
                        for k, v in videos.items()
                        if v["duration"] is not None
                        and timestamps[-1] + v["offset"]
                        <= v["duration"] + 1 / info["fps"]
                    }
                    if len(videos) < config.get("min_views", 1):
                        counters["missing_video"] += 1
                        continue
                    spans = [s for s in annotation[0].get("spans", [])
                             if isinstance(s.get("label"), str) and s["label"].strip()
                             and s["end_time"] > s["start_time"]]
                    starts = [
                        i for i in range(0, len(table) - 1, config["stride"])
                        if config.get("allow_missing_subtask", True) or any(
                            s["start_time"] <= timestamps[i] < s["end_time"] for s in spans
                        )
                    ]
                    if not starts:
                        raise ValueError("No training window")
                    record = {
                        "starts": starts,
                        "package": str(p),
                        "episode_index": idx,
                        "data": str(data),
                        "length": len(table),
                        "fps": info["fps"],
                        "videos": videos,
                        "tasks": tasks,
                        "spans": spans,
                    }
                    handles[split].write(json.dumps(record) + "\n")
                    counters["accepted"] += 1
                    if split == "train":
                        actions, masks = action_arrays(
                            table, config["action_fields"], config["validity_fields"]
                        )
                        n = min(config.get("stats_rows_per_episode", 32), len(table))
                        ix = rng.choice(len(table), n, replace=False)
                        if reservoir_values is None:
                            reservoir_values = np.empty(
                                (max_rows, actions.shape[-1]), dtype=np.float32
                            )
                            reservoir_masks = np.empty(
                                (max_rows, actions.shape[-1]), dtype=bool
                            )
                        for row in ix:
                            seen_rows += 1
                            if kept_rows < max_rows:
                                slot = kept_rows
                                kept_rows += 1
                            else:
                                slot = int(rng.integers(0, seen_rows))
                                if slot >= max_rows:
                                    continue
                            reservoir_values[slot] = actions[row]
                            reservoir_masks[slot] = masks[row]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                counters["invalid_metadata"] += 1
                if len(errors) < 100:
                    errors.append({"package": str(p), "error": str(exc)})
    finally:
        for h in handles.values():
            h.close()
    if not kept_rows:
        raise ValueError("No usable train episodes; cannot fit normalization")
    values, masks = reservoir_values[:kept_rows], reservoir_masks[:kept_rows]
    values = np.where(masks, values, np.nan)
    if np.any(np.sum(masks, 0) == 0):
        raise ValueError("An action dimension has no valid train samples")
    low, high = np.nanquantile(values, [0.01, 0.99], axis=0)
    high = np.maximum(high, low + 1e-5)
    stats = {
        "low": low.tolist(),
        "high": high.tolist(),
        "fields": config["action_fields"],
        "fit_split": "train",
        "sample_rows": len(values),
        "candidate_rows": seen_rows,
        "seed": config.get("seed", 42),
    }
    (output / "normalization.json").write_text(json.dumps(stats, indent=2))
    (output / "report.json").write_text(
        json.dumps({"counts": counters, "errors": errors}, indent=2)
    )
    return counters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        prepare(yaml.safe_load(Path(args.config).read_text()), args.output, args.limit)
    )


if __name__ == "__main__":
    main()
