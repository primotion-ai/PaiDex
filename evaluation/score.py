"""Score all paired trials in the observation camera frame."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import MANIFEST_SHA256, Dataset


def angle(a, b):
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    dot = np.sum(a * b, axis=-1)
    cos = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def project(xyz, camera):
    uvz = xyz @ camera.T
    return uvz[..., :2] / uvz[..., 2:]


def hand_test(points, base, hand, cfg):
    # Mean distance from the observed pose across time and all 21 landmarks.
    motion = np.linalg.norm(points - base, axis=-1).mean(axis=(1, 3)) * 100
    active = motion[:, hand]
    gap = active - motion[:, 1 - hand]
    enough = active >= cfg["active_mean_point_motion_min_cm"]
    margin = cfg["active_minus_other_min_cm"]
    return enough & (gap >= margin), enough & (gap <= -margin)


def target_test(points, base, hand, boxes, camera, cfg, reasons, valid):
    tips = [4, 8, 12, 16, 20]
    start = base[hand, tips].mean(0)
    trajectory = points[:, :, hand][:, :, tips].mean(2)
    valid &= (trajectory[..., 2] > 0.01).all(axis=1)
    uv0 = project(start, camera)
    if start[2] <= 0.01 or not np.isfinite(uv0).all():
        reasons.add("observed_tip_projection_invalid")
    bearings = (boxes[:, :2] + boxes[:, 2:]) / 2 - uv0
    separation = angle(*bearings)
    if separation < cfg["target_bearing_separation_min_deg"]:
        reasons.add("target_bearings_too_close_for_2d_choice")
    if (
        np.linalg.norm(bearings, axis=-1).min()
        < cfg["observed_fingertip_to_target_center_min_px"]
    ):
        reasons.add("observed_tip_center_too_close_to_target_center")
    direction = project(trajectory, camera).mean(1) - uv0
    cm = np.linalg.norm(trajectory.mean(1) - start, axis=-1) * 100
    pixels = np.linalg.norm(direction, axis=-1)
    enough = (cm >= cfg["mean_fingertip_displacement_min_cm"]) & (
        pixels >= cfg["mean_image_displacement_min_px"]
    )
    own, other = (angle(direction, b) for b in bearings)
    gap = other - own
    required = cfg["angular_advantage_min_fraction_of_target_separation"] * separation
    limit = cfg["own_direction_max_angle_deg"]
    passed = enough & (own <= limit) & (gap >= required)
    wrong = enough & ((own > limit) | ((other <= limit) & (-gap >= required)))
    return passed, wrong


@np.errstate(invalid="ignore", divide="ignore", over="ignore")
def score_pair(data, pair, base, points):
    factor = pair["factor"]
    cfg = data.policy[factor]
    camera = np.array(pair["camera_intrinsic"], dtype=float)
    camera[:2] *= (np.array(data.meta["image_size"]) / data.meta["intrinsics_size"])[
        :, None
    ]
    boxes = np.array([c["target_bbox_xyxy"] for c in pair["conditions"]])
    valid = np.isfinite(points).all(axis=(1, 2, 3, 4, 5))
    reasons = set()
    passes, errors = [], []
    for j, condition in enumerate(pair["conditions"]):
        hand = ["left", "right"].index(condition["active_hand"])
        if factor == "hand":
            passed, wrong = hand_test(points[:, j], base, hand, cfg)
        else:
            passed, wrong = target_test(
                points[:, j], base, hand, boxes[[j, 1 - j]], camera, cfg, reasons, valid
            )
        passes.append(passed)
        errors.append(wrong)
    status = np.select(
        [
            ~valid,
            np.full(len(valid), bool(reasons)),
            np.logical_and(*passes),
            np.logical_or(*errors),
        ],
        [
            "invalid_prediction",
            "unscorable_geometry",
            "clear_positive",
            "wrong_tendency",
        ],
        default="insufficient_evidence",
    )
    return {
        "observation_id": pair["observation_id"],
        "pair_id": pair["pair_id"],
        "factor": factor,
        "scorable": not reasons,
        "unscorable_reasons": sorted(reasons),
        "paired_status_per_seed": status.tolist(),
        "paired_pass_rate": None
        if reasons
        else float(np.mean(status == "clear_positive")),
    }


def read_prediction(folder, pair):
    key = pair["observation_id"]
    with np.load(folder / f"{key}.npz", allow_pickle=False) as arrays:
        ids = arrays["condition_ids"].astype(str).tolist()
        expected = [c["condition_id"] for c in pair["conditions"]]
        if str(arrays["observation_id"].astype(str).item()) != key or sorted(
            ids
        ) != sorted(expected):
            raise ValueError(f"Mismatched observation or condition IDs for {key}")
        if not np.array_equal(arrays["seeds"], pair["paired_seed_ids"]):
            raise ValueError(f"Mismatched seeds for {key}")
        points = arrays["points_camera"]
        if points.shape != (4, 2, 32, 2, 21, 3) or points.dtype.kind != "f":
            raise ValueError(
                f"Expected floating point trajectories [4,2,32,2,21,3] for {key}"
            )
        return np.take(points, [ids.index(c) for c in expected], axis=1)


def summarize(records):
    eligible = [r["paired_pass_rate"] for r in records if r["scorable"]]
    return {
        "pairs": len(records),
        "scorable_pairs": len(eligible),
        "paired_evidence_tendency_rate": float(np.mean(eligible)) if eligible else None,
        "seed_pair_status_counts": dict(
            Counter(s for r in records for s in r["paired_status_per_seed"])
        ),
        "unscorable_reasons": dict(
            Counter(s for r in records for s in r["unscorable_reasons"])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = Dataset(args.data, check_images=False)
    run = args.predictions / "run.json"
    if (
        run.exists()
        and json.loads(run.read_text())["dataset_sha256"] != MANIFEST_SHA256
    ):
        raise ValueError("Predictions use a different benchmark release")
    missing = [
        p["observation_id"]
        for p in data.pairs
        if not (args.predictions / (p["observation_id"] + ".npz")).is_file()
    ]
    if missing:
        parser.error(
            f"Missing {len(missing)} predictions, starting with {missing[0]}. Full coverage required."
        )
    results = [
        score_pair(data, p, b, read_prediction(args.predictions, p))
        for p, b in zip(data.pairs, data.baselines(), strict=True)
    ]
    factors = {
        name: summarize([r for r in results if r["factor"] == name])
        for name in ("hand", "target")
    }
    report = json.dumps(
        {"dataset_sha256": MANIFEST_SHA256, "factors": factors},
        indent=2,
        allow_nan=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pairs.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in results)
    )
    (args.output / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
