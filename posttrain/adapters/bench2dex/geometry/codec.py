"""Map measured Bench2Dex joint positions to model slots and restore joint targets."""

import json
from pathlib import Path

import numpy as np
import torch

from . import orca
from .kinematics import Arm, install

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "robots.json").read_text())
TASKS = CFG["tasks"]
ROBOTS = sorted(CFG["robots"])


def rotation(x):
    a, b = x[..., :3], x[..., 3:6]

    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(n <= 1e-12):
            raise ValueError("Degenerate rotation")
        return v / n

    a = unit(a)
    b = unit(b - (a * b).sum(-1, keepdims=True) * a)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


class Codec:
    def __init__(self, task):
        self.task = str(task).zfill(2)
        spec = TASKS[self.task]
        self.robot = spec["robot"]
        self.route = ROBOTS.index(self.robot)
        r = CFG["robots"][self.robot]
        self.names = r["native_names"]
        self.arms = [Arm(a) for a in r["arms"]]
        if spec["limited_ik"]:
            install(self)
        self.idx = [a["index"] for a in r["hands"]]
        self.slot = [a["slot"] for a in r["hands"]]
        self.sign = np.array([a["sign"] for a in r["hands"]], dtype="f")
        self.fixed = spec["fixed"]
        self.active = np.array(spec["mask"], bool)
        self.mask = torch.from_numpy(self.active.copy())
        self.is_orca = self.robot == orca.ROBOT
        if self.is_orca:
            self.mask = orca.pack(self.mask)
        self.stats = {}
        for key in ["state", "action"]:
            self.stats[key] = tuple(
                np.array(r[key][k], np.float64) for k in ("center", "scale")
            )
        self.wrist = np.array(r["wrist_p99"], np.float64)
        with np.load(ROOT / "affine.npz", allow_pickle=False) as z:
            self.affine = [z[self.robot + "_action_" + str(i)] for i in (0, 1)]

    def anchor(self, q):
        q = np.asarray(q, dtype=np.float32)
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("Invalid native qpos")
        s = np.zeros(62, dtype="f")
        s[self.slot] = q[self.idx] * self.sign
        for side, arm in enumerate(self.arms):
            s[29 * side : 29 * side + 9] = arm.encode(q[None], limit=False)[0]
        return s

    def state(self, q):
        s = self.anchor(q)
        c, v = self.stats["state"]
        x = np.r_[
            ((s[:58] - c[:58]) / v[:58]).astype("f"),
            (s[58:] - c[58:62].astype("f")) / v[58:62].astype("f"),
        ]
        x = np.where(self.active[:62], x, 0)
        return orca.pack(torch.from_numpy(x)).numpy() if self.is_orca else x

    def decode(self, pred, q):
        q = np.asarray(q, dtype="f")
        s = self.anchor(q).astype(np.float64)
        x = np.asarray(pred, dtype="f")
        if x.shape != (32, 67) or not np.isfinite(x).all():
            raise ValueError("Expected finite [32,67] actions")
        if self.is_orca:
            x = orca.unpack(x)
        c, v = self.stats["action"]
        raw = np.zeros_like(x)
        raw[:, :58] = x[:, :58].astype(np.float64) * v[:58] + c[:58]
        raw[:, 58:62] = x[:, 58:62] * v[58:62].astype("f") + c[58:62].astype("f")
        for side, start in enumerate((0, 29)):
            y = x[:, start : start + 9].astype(np.float64)
            delta = np.where(abs(y) <= 2, y, np.sign(y) * (1.0 + np.square(y * 0.5)))
            w = self.wrist[:, side]
            delta[:, :3] *= w[:, :3]
            delta[:, 3:] *= w[:, 3:4]
            raw[:, start : start + 3] = s[start : start + 3] + delta[:, :3]
            rot = rotation(s[start + 3 : start + 9]) @ rotation(
                delta[:, 3:] + [1, 0, 0, 0, 1, 0]
            )
            raw[:, start + 3 : start + 9] = np.concatenate(
                (rot[..., 0], rot[..., 1]), axis=-1
            )
        # Preserve the original adapter's float32 round trip before solving IK.
        offset, scale = self.affine
        raw = ((raw - offset) / scale) * scale + offset
        out = np.empty((32, len(q)), dtype="f")
        out[:, self.idx] = raw[:, self.slot] * self.sign
        for i, arm in enumerate(self.arms):
            seed = q[arm.idx]
            for t, p in enumerate(raw[:, 29 * i : 29 * i + 9]):
                seed = arm.solve(p, seed)
                out[t, arm.idx] = seed
        for f in self.fixed:
            out[:, f["native_index"]] = f["native_value"]
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite IK result")
        return out
