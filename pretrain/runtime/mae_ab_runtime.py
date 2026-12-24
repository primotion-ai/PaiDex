from train_video32_phoenix import validate_variant as original_validate, make_schedules, verify_joint_training as original_verify, validate_phoenix_config

_checkpoint_config = None

def validate_variant(config):
    global _checkpoint_config
    _checkpoint_config = dict(config)
    validated = dict(config)
    if not config.get("checkpoint_flow_repeats"):
        assert config.get("qwen_num_hidden_layers") == 32
        assert not config.get("qwen_checkpoint_vision_layers")
        text = config.get("qwen_checkpoint_text_layers", [])
        assert bool(text) == config.get("gradient_checkpointing", False)
        assert len(set(text)) == len(text) and all(0 <= i < 32 for i in text)
    if config.get('joint58_rvq_enabled'):
        assert config['loss_weights']=={'action':1.,'subtask':0.,'discrete':0.01}
        assert config.get('compute_discrete_loss') is False
        original_validate({**validated,
                           'loss_weights':{'action':1.,'subtask':0.,'discrete':0.},'checkpoint_steps':[]})
    else:
        original_validate({**config,'checkpoint_steps':[]})

def verify_joint_training(model):
    assert _checkpoint_config is not None
    actual_layers = len(model.backbone.model.language_model.layers)
    assert actual_layers == _checkpoint_config.get('qwen_num_hidden_layers', 32)
    if _checkpoint_config.get('checkpoint_flow_repeats') or actual_layers == 32 and _checkpoint_config.get('gradient_checkpointing', False) and _checkpoint_config.get('qwen_checkpoint_text_layers') == list(range(32)):
        return original_verify(model)
    if model.phoenix_config.get("enabled"):
        from train_phoenix_channelconcat448 import verify_joint_training as verify_trainability
    else:
        from train_headpred_low_vlm_old_new import verify_joint_training as verify_trainability
    verify_trainability(model)
    language = model.backbone.model.language_model
    vision = model.backbone.model.visual
    expected = _checkpoint_config.get('qwen_checkpoint_text_layers', []) if _checkpoint_config.get('gradient_checkpointing') else []
    assert bool(getattr(language, 'gradient_checkpointing', False)) == bool(expected)
    assert not getattr(vision, 'gradient_checkpointing', False)
    assert [i for i,m in enumerate(language.layers) if getattr(m, 'gradient_checkpointing', False)] == expected
    assert not any(getattr(m, 'gradient_checkpointing', False) for m in vision.blocks)
    assert not model.checkpoint_flow_repeats
    print(dict(event='checkpoint_placement_verified', language_layers=expected, vision=False, action=False), flush=True)

def audit_optimizer(model,optimizer):
    import hashlib,json,os
    from pathlib import Path
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode());h.update(p.detach().reshape(-1)[:16].float().cpu().numpy().tobytes())
    assert model.joint58_rvq is not None and model.vlm_state_projector is not None
    assert model.loss_weights == dict(action=1.,subtask=0.,discrete=.01)
    assert not model.compute_discrete_loss
    assert model.action_head.use_state
    assert model.phoenix_encoder is None
    assert not model.phoenix_config.get('enabled')
    report=dict(rank=int(os.getenv('RANK',0)),initialization_sample_sha256=h.hexdigest(),mae_present=False,joint58_rvq=True,groups=[dict(name=g['name'],lr=g['lr'],numel=sum(p.numel() for p in g['params'])) for g in optimizer.param_groups])
    r=Path(os.environ['PAIDEX_METRICS_DIR']);r.mkdir(parents=True,exist_ok=True)
    (r/f'optimizer_groups_rank{report["rank"]}.json').write_text(json.dumps(report,indent=2))
