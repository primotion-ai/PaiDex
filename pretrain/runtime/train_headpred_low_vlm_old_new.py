"""Opt-in trainer with separate VLM and action cosine learning-rate floors."""
from pathlib import Path
import math


def validate_variant(config):
    expected = dict(freeze_backbone=False, backbone_learning_rate=1.25e-6, backbone_min_learning_rate=1.25e-7,
                    action_learning_rate=1.25e-5, action_min_learning_rate=1.25e-7,
                    checkpoint_every=config['checkpoint_every'], max_steps=config['max_steps'], warmup_steps=config['warmup_steps'],
                    subtask_dropout=0., compute_subtask_loss=False, compute_discrete_loss=False)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value}, got {config.get(key)}")
    if config.get('loss_weights') != {'action':1., 'subtask':0., 'discrete':0.}:
        raise ValueError('Expected hand/head flow loss without subtask supervision')
    if config.get('checkpoint_steps') != []:
        raise ValueError('Unexpected additional checkpoint steps')


def verify_joint_training(model):
    if getattr(model, '_action_only_frozen_backbone', False):
        raise RuntimeError('Unexpected frozen-backbone runtime flag')
    if not all(p.requires_grad for p in model.backbone.parameters()):
        raise RuntimeError('All VLM parameters must be trainable in the low-VLM trial')
    if not all(p.requires_grad for p in model.action_head.parameters()):
        raise RuntimeError('All action expert parameters must be trainable')


def make_schedules(groups, config, base_schedule):
    schedules = []
    for group in groups:
        name = group.get('name')
        if name not in ('backbone', 'action'):
            schedules.append(base_schedule)
            continue
        peak = float(group['lr'])
        floor = float(config[name + '_min_learning_rate'])
        if not math.isfinite(peak) or not math.isfinite(floor) or not 0 <= floor <= peak or peak <= 0:
            raise ValueError(f'Invalid {name} learning-rate floor')
        def schedule(step, ratio=floor/peak):
            if step < config['warmup_steps']:
                return base_schedule(step)
            return ratio + (1-ratio) * base_schedule(step)
        schedules.append(schedule)
    return schedules


