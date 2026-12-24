from .models.backbone import build_backbone
from .models.policy import PaidexPolicy

def build_policy(model_config, training_config):
    keys = (
        "action_dim",
        "horizon",
        "bins",
        "mot_width",
        "mot_layers",
        "mot_final_norm",
        "mot_heads",
        "state_dim",
        "action_expert",
        "use_state",
        "head_motion_conditioning",
        "head_motion_fps",
        "head_prediction",
        "phoenix",
        "joint58_rvq",
        "continuous_state_token",
        "head_normalization",
    )
    return PaidexPolicy(
        build_backbone(model_config),
        **{k: model_config[k] for k in keys if k in model_config},
        loss_weights=training_config["loss_weights"],
        action_group_loss_weights=training_config.get("action_group_loss_weights"),
        compute_discrete_loss=training_config.get("compute_discrete_loss", True),
        compute_subtask_loss=training_config.get("compute_subtask_loss", True),
        action_flow_schedule=training_config.get("action_flow_schedule","legacy_beta"),
        flow_repeats=training_config.get('flow_repeats',1),
        flow_parallel_samples=training_config.get("flow_parallel_samples", 1),
        checkpoint_flow_repeats=training_config.get('checkpoint_flow_repeats',False),
    )


