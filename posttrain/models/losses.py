"""Exactly three objectives; every reduction excludes invalid targets."""

import torch
from torch.nn import functional as F


def masked_mse(prediction, target, mask, sample_weights=None):
    error = (prediction.float() - target.float()).square()
    mask = mask.bool()
    if sample_weights is not None:
        valid = mask.flatten(1).sum(1)
        sums = error.masked_fill(~mask, 0).flatten(1).sum(1)
        return ((sums / valid.clamp_min(1)) * sample_weights).sum() / (valid > 0).sum().clamp_min(1)
    return error.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def joint58_group_mse(prediction, target, mask, sample_weights=None):
    """Raw masked MSE for XYZ6, rotation12, and joint40 across both hands."""
    if prediction.shape != target.shape or prediction.shape != mask.shape or prediction.shape[-1] != 58:
        raise ValueError("Expected matching joint58 prediction, target, and mask")
    groups = {
        "xyz": (slice(0, 3), slice(29, 32)),
        "rotation": (slice(3, 9), slice(32, 38)),
        "joint": (slice(9, 29), slice(38, 58)),
    }
    return {
        name: masked_mse(
            torch.cat([prediction[..., s] for s in slices], dim=-1),
            torch.cat([target[..., s] for s in slices], dim=-1),
            torch.cat([mask[..., s] for s in slices], dim=-1), sample_weights,
        )
        for name, slices in groups.items()
    }


def masked_ce(logits, labels, mask=None):
    valid = labels.ne(-100)
    if mask is not None:
        valid = valid & mask.bool()
    safe_labels = labels.masked_fill(~valid, -100)
    error = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        safe_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    )
    return error.sum() / valid.sum().clamp_min(1)


class ActionQuantizer:
    """Uniform bins on TRAIN-set quantile-normalized [-1,1] coordinates."""

    def __init__(self, bins=256):
        if bins < 2:
            raise ValueError("bins must be >=2")
        self.bins = bins

    def encode(self, values):
        return (
            (((values.clamp(-1, 1) + 1) / 2) * self.bins)
            .floor()
            .long()
            .clamp(0, self.bins - 1)
        )

    def decode(self, indices):
        return (indices.float() + 0.5) * 2 / self.bins - 1
