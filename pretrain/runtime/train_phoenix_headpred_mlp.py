"""Fresh baseline training plus frozen Phoenix backbone / trainable projector."""
from pathlib import Path
import math

from train_headpred_low_vlm_old_new import (
    validate_variant as validate_baseline,
    verify_joint_training as verify_baseline,

)


def validate_variant(config):
    validate_baseline(config)
    if config.get('projector_learning_rate') != 1e-4 or config.get('projector_min_learning_rate') != 1e-5:
        raise ValueError('Expected projector LR 1e-4 -> 1e-5')


def validate_phoenix_config(model, data):
    phoenix = model.get('phoenix', {})
    if not phoenix.get('enabled') or phoenix.get('output_source') != 'backbone' or phoenix.get('image_size') != 256:
        raise ValueError('Require frozen Phoenix EMA backbone at 256px')
    if (phoenix.get('projector_type') != 'mlp' or phoenix.get('output_grid_size') != 16
            or phoenix.get('position_encoding') != 'separate_visual_mrope'):
        raise ValueError('Require LN-Linear-GELU-Linear projector, 16x16 output and separate visual MRoPE')
    if (data.get('image_size') != 448 or data.get('augmentation', {}).get('enabled')
            or not model.get('head_prediction') or model.get('action_dim') != 67
            or not data.get('head_motion_target') or not data.get('head_motion_conditioning', {}).get('enabled')
            or model.get('head_motion_conditioning')):
        raise ValueError('Require Qwen 448px, augmentation off, hand58+head9 prediction without future-head input')


def verify_joint_training(model):
    verify_baseline(model)
    if model.phoenix_encoder is None or model.phoenix_projector is None:
        raise RuntimeError('Missing Phoenix branch')
    if any(p.requires_grad for p in model.phoenix_encoder.parameters()):
        raise RuntimeError('Phoenix must remain frozen')
    if not all(p.requires_grad for p in model.phoenix_projector.parameters()):
        raise RuntimeError('Projector must be trainable')
    # Baseline model.float() is for trainable FP32 optimizer parameters.
    # Restore the frozen branch to its configured precision before prepare().
    model.phoenix_encoder.dino.to(dtype=model.phoenix_encoder.compute_dtype)
    model.phoenix_encoder.eval()


def make_schedules(groups, config, base_schedule):
    schedules = []
    for group in groups:
        name, peak = group['name'], float(group['lr'])
        if name not in ('backbone', 'action', 'projector'):
            raise ValueError(f'Unexpected trainable group: {name}')
        floor = float(config[name + '_min_learning_rate'])
        if not math.isfinite(peak) or not math.isfinite(floor) or not 0 <= floor <= peak or peak <= 0:
            raise ValueError(f'Invalid {name} learning rate')
        def schedule(step, ratio=floor/peak):
            if step < config['warmup_steps']:
                return base_schedule(step)
            return ratio + (1-ratio) * base_schedule(step)
        schedules.append(schedule)
    return schedules


