"""Orca-only model-space permutation, applied after native normalization."""
import json
from pathlib import Path
import numpy as np
import torch

ROBOT = 'multi_panda_with_orca'
SOURCE = [58, 60]
DEST = [14, 43]
LAYOUT = dict(version='orca58_v1', robot=ROBOT, state_width=58, action_width=67,
              valid_width=58, normalized_source=SOURCE, model_slots=DEST,
              joints=['left_wrist', 'right_wrist'])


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


class Collate58:
    def __init__(self, base):
        self.base = base

    def __call__(self, samples):
        batch = self.base(samples)
        mask = batch['action_mask']
        if not mask[:, 0, SOURCE].all() or mask[..., 62:].any():
            raise ValueError("Unexpected Orca action mask")
        batch['state'] = pack(batch['state'])[:, :58].contiguous()
        batch['action'] = pack(batch['action'])
        batch['action_mask'] = pack(mask)
        return batch


class OrcaCodec:
    """Pass state and mask to policy, then decode with actions()."""
    def __init__(self, checkpoint=None):
        from posttrain.adapters.bench2dex.base.sft2b.deployment_codec import NativeCodec
        if checkpoint is None:
            self.native = NativeCodec(ROBOT)
        else:
            import hashlib
            path = Path(checkpoint)
            meta = json.loads((path/'progress.json').read_text())['meta']
            assert meta['layout'] == LAYOUT and meta['robot'] == ROBOT
            norm = path/'normalization.json'
            assert hashlib.sha256(norm.read_bytes()).hexdigest() == meta['norm']
            from posttrain.adapters.bench2dex.base.src.anatomical import MAP_FILE
            assert hashlib.sha256(MAP_FILE.read_bytes()).hexdigest() == meta['maps']
            self.native = NativeCodec(ROBOT, norm)
        self.mask = pack(torch.as_tensor(self.native.hand.mask)).numpy()
        assert self.mask[DEST].all() and self.mask.sum() == self.native.hand.mask.sum()

    def state(self, qpos):
        return pack(torch.from_numpy(self.native.state(qpos)))[:58].numpy()

    def actions(self, out, qpos):
        return self.native.actions(unpack(out), qpos)
