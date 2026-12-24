import numpy as np

ROBOT = "multi_panda_with_orca"
SOURCE = [58, 60]
DEST = [14, 43]


def pack(x):
    if x[..., DEST].any() or x[..., [59, 61]].any():
        raise ValueError("Orca slot collision")
    result = x.clone()
    result[..., DEST] = x[..., SOURCE]
    result[..., 58:] = 0
    return result


def unpack(y):
    """Move predicted, normalized wrist angles back before native decoding."""
    y = np.asarray(y)
    if y.shape[-1] not in (58, 67):
        raise ValueError("Expected 58 or 67 coordinates")
    z = np.zeros((*y.shape[:-1], 67), dtype=y.dtype)
    z[..., :58] = y[..., :58]
    z[..., SOURCE] = y[..., DEST]
    z[..., DEST] = 0
    return z
