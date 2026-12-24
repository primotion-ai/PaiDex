"""Train the existing channel-fusion policy using the published video32 release."""
from pathlib import Path
from train_phoenix_channelconcat448 import (
    validate_variant as validate_channel, validate_phoenix_config as validate_channel_model,
    verify_joint_training as verify_channel, make_schedules
)
from train_headpred_low_vlm_old_new import verify_joint_training as verify_baseline


def validate_variant(config):
    if config.get('verification_only'):
        if not 2 <= config['max_steps'] <= 32 or config['warmup_steps'] > config['max_steps']:
            raise ValueError('Verification must have a bounded 2..32 update budget')
    validate_channel(config)
    language = config['qwen_num_hidden_layers']
    text = config.get('qwen_checkpoint_text_layers', [])
    vision = config.get('qwen_checkpoint_vision_layers', [])
    action = config['checkpoint_flow_repeats']
    blocks = {(24, True): 24, (32, True): 27, (32, False): 0}[language, action]
    if action and (text != list(range(language)) or vision != list(range(blocks))):
        raise ValueError('Wrong activation checkpoint placement')
    if config['batch_size'] < 1 or config['gradient_accumulation'] != 1:
        raise ValueError('Unexpected per-device batch size or accumulation')


def validate_phoenix_config(model,data):
    from paidex_pretrain.data.augmentation import RECIPE
    if data.get('augmentation') != RECIPE:
        raise ValueError('Expected OpenPI PyTorch image augmentation')
    if model.get('phoenix',{}).get('enabled'):
        validate_channel_model(model,data)
    if (data.get('storage_format') != 'video32_joint67_h265_crf18_intra_v1'
            or data.get('video32_verify_rgb') is not False or data.get('image_size') != 448
            or not model.get('head_prediction') or model.get('action_dim') != 67
            or model.get('head_motion_conditioning')):
        raise ValueError('Require video32 448px t0, joint67 targets and no future-head input')


def verify_joint_training(model):
    layers = model.backbone.model.language_model.layers
    vision = model.backbone.model.visual
    active = model.checkpoint_flow_repeats
    assert len(layers) in (24, 32) and len(model.action_head.layers) == len(layers)
    assert all(getattr(m, "gradient_checkpointing", False) for m in layers)
    assert bool(vision.gradient_checkpointing) == active
    assert all(bool(getattr(m, "gradient_checkpointing", False)) == active for m in vision.blocks)
    if len(layers) == 24:
        assert model.memory_indices == [4, 8, 12, 16, 20, 24]
    if model.phoenix_config.get('enabled'):
        verify_channel(model)
    else:
        verify_baseline(model)


