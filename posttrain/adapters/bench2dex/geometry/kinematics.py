import numpy as np
from scipy.spatial.transform import Rotation


def unit(x):
    n = np.linalg.norm(x)
    if n < 1e-9:
        raise ValueError("Degenerate frame axis")
    return x / n


class Arm:
    def __init__(self, spec):
        self.base = np.asarray(spec["root_to_camera"])
        self.palm = np.asarray(spec["palm"])
        self.steps = []
        self.idx = []
        self.lo = []
        self.hi = []
        fixed = np.eye(4)
        for j in spec["chain"]:
            fixed = fixed @ np.asarray(j["origin"])
            if "idx" in j:
                self.steps.append((fixed, np.array(j["axis"])))
                fixed = np.eye(4)
                self.idx.append(j["idx"])
                self.lo.append(j["limits"][0])
                self.hi.append(j["limits"][1])
        self.tip = fixed @ self.palm
        self.lo = np.array(self.lo)
        self.hi = np.array(self.hi)

    def fk(self, q, axes=False):
        q = np.asarray(q)
        T = np.broadcast_to(self.base, (*q.shape[:-1], 4, 4))
        points = []
        dirs = []
        for i, (fixed, axis) in enumerate(self.steps):
            T = T @ fixed
            if axes:
                points.append(T[:3, 3].copy())
                dirs.append(T[:3, :3] @ axis)
            theta = q[..., i, None] * axis
            rot = (
                Rotation.from_rotvec(theta.reshape(-1, 3))
                .as_matrix()
                .reshape(*q.shape[:-1], 3, 3)
            )
            T = T.copy()
            T[..., :3, :3] = T[..., :3, :3] @ rot
        T = T @ self.tip
        if axes:
            J = np.concatenate([np.cross(dirs, T[:3, 3] - points), dirs], axis=1).T
            return T, J
        return T

    def encode(self, native, limit=False):
        q = native[..., self.idx]
        T = self.fk(np.clip(q, self.lo, self.hi) if limit else q)
        return np.concatenate([T[..., :3, 3], T[..., :3, 0], T[..., :3, 1]], axis=-1)

    def solve(self, p, q0):
        try:
            x = unit(p[3:6])
            y = unit(p[6:9] - x * (x @ p[6:9]))
        except ValueError:
            return q0.copy()
        goal = np.stack([x, y, np.cross(x, y)], axis=1)
        err = lambda T: np.r_[
            p[:3] - T[:3, 3], Rotation.from_matrix(goal @ T[:3, :3].T).as_rotvec()
        ]
        q = np.clip(q0, self.lo, self.hi)
        w = np.array([1, 1, 1, 0.25, 0.25, 0.25])
        for _ in range(40):
            T, J = self.fk(q, True)
            e = err(T) * w
            if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 2.5e-5:
                break
            J = J * w[:, None]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e)
            dq *= min(1.0, 0.25 / max(np.max(np.abs(dq)), 1e-10))
            for alpha in (1.0, 0.5, 0.25, 0.125):
                trial = np.clip(q + alpha * dq, self.lo, self.hi)
                if np.linalg.norm(err(self.fk(trial)) * w) < np.linalg.norm(e):
                    q = trial
                    break
            else:
                break
        return q


W = np.array([1.0, 1.0, 1.0, 0.25, 0.25, 0.25])


def solve_limited(arm, original, p, seed):
    ref = original(p, seed)
    try:
        x = unit(p[3:6])
        y = unit(p[6:9] - x * (x @ p[6:9]))
    except ValueError:
        return ref
    goal = np.stack([x, y, np.cross(x, y)], axis=1)

    def error(T):
        return (
            np.r_[
                p[:3] - T[:3, 3], Rotation.from_matrix(goal @ T[:3, :3].T).as_rotvec()
            ]
            * W
        )

    # For the redundant Panda chain, steer away from the base stop in
    # the Jacobian null space while preserving the requested wrist pose.
    if ref[0] < -1.78:
        T, J = arm.fk(ref, True)
        if np.linalg.norm(error(T)) < 0.002:
            direction = np.linalg.svd(J, full_matrices=True)[2][-1]
            scale = min(0.035, 0.30 * (-1.78 - ref[0]))
            shift = direction * np.sign(direction[0]) * scale / max(abs(direction))
            if abs(direction[0]) > 0.15:
                trial = original(p, np.clip(ref + shift, arm.lo, arm.hi))
                if (
                    trial[0] > ref[0] + 0.0001
                    and max(abs(trial - ref)) <= 0.04
                    and np.linalg.norm(error(arm.fk(trial))) < 0.00005
                ):
                    return trial
    e0 = error(arm.fk(ref))
    if np.linalg.norm(e0) < 0.002:
        return ref
    start = np.clip(seed, arm.lo, arm.hi)
    radius = max(0.05, float(np.max(np.abs(ref - start))))
    lo = np.maximum(arm.lo, start - radius)
    hi = np.minimum(arm.hi, start + radius)

    def step(q, J, e):
        # Freeze only axes violating the box, then solve again on the free set.
        dq = np.zeros(7)
        free = np.ones(7, bool)
        for _ in range(7):
            A = J[:, free]
            b = e - J @ dq
            dq[free] = A.T @ np.linalg.solve(A @ A.T + 2e-5 * np.eye(6), b)
            trial = q + dq
            v = np.maximum(trial - hi, lo - trial)
            v[~free] = -1.0
            j = int(np.argmax(v))
            if v[j] <= 1e-10:
                break
            dq[free] = 0.0
            dq[j] = np.clip(trial[j], lo[j], hi[j]) - q[j]
            free[j] = False
        return dq

    q = np.clip(ref, lo, hi)
    best = float(e0 @ e0)
    for _ in range(8):
        T, J = arm.fk(q, True)
        e = error(T)
        if e @ e < 1e-10:
            break
        dq = step(q, W[:, None] * J, e)
        if np.max(abs(dq)) < 1e-6:
            break
        for alpha in (1.0, 0.5, 0.25, 0.125):
            nxt = np.clip(q + alpha * dq, lo, hi)
            e = error(arm.fk(nxt))
            if e @ e < best - 1e-13:
                q = nxt
                best = float(e @ e)
                break
        else:
            break
    return q if best < float(e0 @ e0) * 0.9999 else ref


def install(native):
    from functools import partial

    for arm in native.arms[:1]:
        arm.solve = partial(solve_limited, arm, arm.solve)
