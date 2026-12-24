"""Fresh action pretraining: trainable Qwen + zero-extended merger, frozen Phoenix."""
from pathlib import Path
from train_headpred_low_vlm_old_new import validate_variant as validate_baseline, verify_joint_training as verify_baseline
from train_phoenix_headpred_mlp import make_schedules


def validate_variant(config):
    validate_baseline(config)
    if config["checkpoint_every"] <= 0:
        raise ValueError("Checkpoint interval must be positive")
    if config.get('projector_learning_rate') != 1.25e-6 or config.get('projector_min_learning_rate') != 1.25e-7:
        raise ValueError('All VLM/merger learning rates must be 1.25e-6 -> 1.25e-7')


def validate_phoenix_config(model,data):
    phi=model.get('phoenix',{})
    if (not phi.get('enabled') or phi.get('fusion_type')!='channel_concat_merger'
            or phi.get('output_source')!='backbone' or phi.get('image_size')!=448
            or phi.get('output_grid_size')!=28 or phi.get('normalization_dtype')!='encoder'
            or phi.get('conv3x3') is not False):
        raise ValueError('Require frozen 448px Phoenix backbone, channel concat, independent norms and no Conv3x3')
    if (data.get('image_size')!=448 or data.get('phoenix_image_size')!=448
            or data.get('augmentation',{}).get('enabled')
            or not model.get('head_prediction') or model.get('action_dim')!=67
            or model.get('head_motion_conditioning') or not data.get('head_motion_target')):
        raise ValueError('Require aligned current 448px images and existing joint67/head prediction targets')


def verify_joint_training(model):
    verify_baseline(model)
    from paidex_pretrain.models.phoenix_channelconcat import ChannelConcatMerger
    merger=model.backbone.model.visual.merger
    if not isinstance(merger,ChannelConcatMerger):raise RuntimeError('Missing channel-concat merger')
    if model.phoenix_encoder is None or any(p.requires_grad for p in model.phoenix_encoder.parameters()):
        raise RuntimeError('Phoenix must remain frozen')
    if not all(p.requires_grad for p in merger.parameters()):raise RuntimeError('Merger must be trainable')
    model.phoenix_encoder.to(dtype=model.phoenix_encoder.compute_dtype).eval()


