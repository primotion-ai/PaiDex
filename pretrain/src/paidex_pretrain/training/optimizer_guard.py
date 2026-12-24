"""Avoid CUDA foreach lerp overruns on very large flattened Adam parameters."""
import torch


def guard_large_adamw_foreach(optimizer):
    """Apply after ZeRO flattening and checkpoint restore, before any update.

    PyTorch 2.8 CUDA foreach_lerp_ can overrun the final chunk for tensors
    larger than signed-int32 indexing. Such an overrun may corrupt an adjacent
    second-moment buffer. Single-tensor AdamW uses the safe TensorIterator path.
    Smaller groups retain their configured backend.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        return []
    changed = []
    for index, group in enumerate(optimizer.param_groups):
        largest = max((p.numel() for p in group['params'] if p.is_cuda), default=0)
        if largest > 2**31 - 1 and group.get('foreach') is not False and not group.get('fused'):
            group['foreach'] = False
            changed.append({'group': index, 'largest_parameter_numel': largest,
                            'foreach': False, 'reason': 'CUDA foreach lerp int32 overrun guard'})
    return changed
