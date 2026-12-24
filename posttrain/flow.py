from collections.abc import Mapping

import torch


def integrate(noise, mask, steps, velocity):
    """Euler integration in the noise-to-action direction with masked slots."""
    if steps < 1:
        raise ValueError("flow_steps must be positive")
    x = noise * mask
    for i in range(steps):
        t = x.new_full((len(x),), i / steps)
        x = (x + velocity(x, t) / steps) * mask
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite prediction")
    return x


def move(x, device):
    if isinstance(x, Mapping):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(move(v, device) for v in x)
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    return x
