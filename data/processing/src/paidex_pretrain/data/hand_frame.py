"""Observation-fixed, independent right-handed frames for two 21-joint hands.

R columns are local axes in world coordinates. Delta is displacement of EACH
joint from its observation position, not position relative to a future wrist.
The wrist delta therefore preserves hand translation.
"""

import numpy as np

REPRESENTATION = "bimanual_fixed_wrist_delta_v1"
ACTION_DIM = 126
STATE_DIM = 135
HEAD_STATE_REPRESENTATION = "hand135_head_world_xyz_xyzw_v1"


def initial_state_scale(include_head=False):
    scale = np.full(STATE_DIM + (7 if include_head else 0), 1e-5)
    scale[129:135] = 1
    if include_head:
        scale[-4:] = 1
    return scale


def append_head_pose(state, pose):
    """Append CURRENT stored head/pose in world coordinates: xyz + xyzw."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Invalid current head/pose")
    if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-3, rtol=0):
        raise ValueError("Current head quaternion is not unit length")
    return np.concatenate((state, pose))


def hand_frames(anchor, epsilon=1e-6):
    """Return origins [2,3] and local-to-world rotations [2,3,3].

    Joint layout: wrist 0, index MCP 5, middle MCP 9, pinky MCP 17.
    Degenerate observed palms are rejected; future poses never define the frame.
    """
    points = np.asarray(anchor, dtype=np.float64).reshape(2, 21, 3)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite observation hand coordinates")
    origins = points[:, 0].copy()
    y = points[:, 9] - origins
    y_norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(y_norm < epsilon):
        raise ValueError("Degenerate wrist-to-middle MCP axis")
    y /= y_norm
    x = points[:, 5] - points[:, 17]
    x -= np.sum(x * y, axis=-1, keepdims=True) * y
    x_norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(x_norm < epsilon):
        raise ValueError("Degenerate lateral palm axis")
    x /= x_norm
    z = np.cross(x, y)
    return origins, np.stack((x, y, z), axis=-1)


def encode_window(anchor, future):
    """Return raw metric delta, state, and inverse-transform metadata.

    State: 126 local current-shape coordinates; right wrist relative to left (3);
    first two columns of R_left.T @ R_right in column order (6). No mirroring.
    """
    anchor = np.asarray(anchor, dtype=np.float64).reshape(2, 21, 3)
    future = np.asarray(future, dtype=np.float64).reshape(-1, 2, 21, 3)
    if not np.isfinite(future).all():
        raise ValueError("Nonfinite future hand coordinates")
    origins, rotations = hand_frames(anchor)
    shape = np.einsum("hji,hkj->hki", rotations, anchor - origins[:, None])
    delta = np.einsum("hji,thkj->thki", rotations, future - anchor[None])
    relative_position = rotations[0].T @ (origins[1] - origins[0])
    relative_rotation = rotations[0].T @ rotations[1]
    state = np.concatenate(
        (shape.ravel(), relative_position, relative_rotation[:, :2].T.ravel())
    )
    return (
        delta.reshape(-1, ACTION_DIM),
        state,
        {
            "anchor_world": anchor.reshape(ACTION_DIM),
            "origins": origins,
            "rotations": rotations,
        },
    )


def decode_delta(delta, anchor_world, rotations):
    """Recover every future world joint using the SAME observation rotations."""
    delta = np.asarray(delta, dtype=np.float64).reshape(-1, 2, 21, 3)
    anchor = np.asarray(anchor_world, dtype=np.float64).reshape(2, 21, 3)
    rotations = np.asarray(rotations, dtype=np.float64).reshape(2, 3, 3)
    return (np.einsum("hij,thkj->thki", rotations, delta) + anchor).reshape(
        -1, ACTION_DIM
    )


class SymmetricNormalizer:
    """Zero-preserving independent action/state scaling; action clipping explicit."""

    def __init__(self, stats, kind="action"):
        self.stats = stats
        if stats.get("representation") != REPRESENTATION:
            raise ValueError(
                "Expected fixed-wrist delta normalization; rebuild dataset"
            )
        self.scale = np.asarray(stats[kind + "_scale"], dtype=np.float32)
        expected = (
            ACTION_DIM
            if kind == "action"
            else STATE_DIM
            + (
                7
                if stats.get("state_representation") == HEAD_STATE_REPRESENTATION
                else 0
            )
        )
        if self.scale.shape != (expected,) or not np.all(
            np.isfinite(self.scale) & (self.scale > 0)
        ):
            raise ValueError("Invalid normalization scales")
        self.kind = kind
        self.offset = np.zeros_like(self.scale)
        if kind + "_q01" in stats:
            low = np.asarray(stats[kind + "_q01"], dtype=np.float32)
            high = np.asarray(stats[kind + "_q99"], dtype=np.float32)
            if low.shape != self.scale.shape or high.shape != self.scale.shape or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high < low):
                raise ValueError("Invalid quantile bounds")
            self.offset = (low + high) / 2
            self.scale = np.maximum((high - low) / 2, 1e-6)
        self.low, self.high = self.offset - self.scale, self.offset + self.scale

    def encode(self, values, mask=None):
        values = (np.asarray(values, dtype=np.float32) - self.offset) / self.scale
        if self.kind == "action":
            values = np.clip(values, -1, 1)
        if mask is not None:
            values = np.where(mask, values, 0)
        return values.astype(np.float32)

    def decode(self, values):
        return np.asarray(values) * self.scale + self.offset
