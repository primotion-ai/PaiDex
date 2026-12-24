"""Scheme C. Initialize independent Shadow wrist coordinates from pretrained finger axes."""
import json
import torch
from posttrain.adapters.bench2dex.base.src.anatomical import MAP_FILE
from posttrain.adapters.bench2dex.mt_model import build

SOURCES=(13,14,42,43)
TARGETS=(58,59,60,61)
SCALE=0.5

def spec():
    return dict(method='scaled_copy_C',source_slots=list(SOURCES),target_slots=list(TARGETS),
                input_gain=SCALE,output_gain=SCALE,shared_parameters=False)

def projections(model):
    net=model.base
    # Present each matrix as [coordinate, features], including the three input maps.
    return dict(vlm_state=net.vlm_state_projector[0].weight.T,
                state=net.action_head.state_in[0].weight.T,
                action_in=net.action_head.action_in[0].weight.T,
                action_out=model.shared_out[2].weight)

@torch.no_grad()
def initialize_wrist(model,gain=SCALE):
    hands=json.loads(MAP_FILE.read_bytes())['robots']['multi_ur5_shadow_hand_with_flange']['hands']
    axes={h['slot']:(h['side'],h['axis']) for h in hands}
    for i,(source,target) in enumerate(zip(SOURCES,TARGETS)):
        side=('left','right')[i//2]
        axis=('FE','AA')[i%2]
        if axes[source]!=(side,'index_MCP_'+axis) or axes[target]!=(side,'wrist_'+axis):
            raise ValueError('Shadow axis mismatch')
    for name,matrix in projections(model).items():
        src=matrix[list(SOURCES)]
        dst=matrix[58:62]
        expected=src*gain
        dst.copy_(expected)
        if not torch.equal(dst,expected) or not torch.isfinite(dst).all() or not dst.float().norm(dim=1).gt(0).all():
            raise ValueError('Invalid wrist initialization: '+name)

def build_four(checkpoint,cfg,device='cuda'):
    if cfg['wrist_init']!=spec():
        raise ValueError('Wrong wrist initialization contract')
    model=build(checkpoint,initial=cfg['initial'],device=device)
    if checkpoint is None:
        initialize_wrist(model)
    return model
