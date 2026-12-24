"""Batched, independent residual MLPs around one pretrained shared policy."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from posttrain.adapters.bench2dex.current_inputs import install_current
from posttrain.adapters.bench2dex.mt_data import SEED, INIT, ROBOTS, ROUTES, SOURCE

JOINTS = [*range(9,29),*range(38,62)]
GROUPS = [[0,1,2,29,30,31],[*range(3,9),*range(32,38)],JOINTS]


class RoutedMLP(nn.Module):
    """The leading weight axis is the robot, never the task or the batch."""
    def __init__(self, n_in, n_out, hidden=256):
        super().__init__()
        n=len(ROBOTS)
        self.up=nn.Parameter(torch.empty(n,n_in,hidden))
        self.down=nn.Parameter(torch.zeros(n,hidden,n_out))
        nn.init.uniform_(self.up,-1/math.sqrt(n_in),1/math.sqrt(n_in))

    def forward(self,x,body):
        y = F.silu(torch.bmm(x,self.up.index_select(0,body)))
        return torch.bmm(y,self.down.index_select(0,body))


def group_errors(pred,target,mask):
    # First reduce valid timesteps and slots within each sample, then average
    # its valid groups. A 62-DoF mask must not outweigh a 30-DoF one.
    err=(pred.float()-target.float()).square().masked_fill(~mask,0.)
    vals=[]
    counts=[]
    for ids in GROUPS:
        n=mask[...,ids].sum((1,2))
        counts.append(n)
        vals.append(err[...,ids].sum((1,2))/n.clamp_min(1))
    groups=torch.stack(vals,1)
    active=torch.stack(counts,1).gt(0)
    return groups,groups.sum(1)/active.sum(1).clamp_min(1)


class MultiPolicy(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.base=install_current(net)
        self.shared_out=net.action_head.action_out
        # Keep the original output projection and expose its input to the 12 decoders.
        net.action_head.action_out=nn.Identity()
        self.states=RoutedMLP(62,62)
        self.hands=RoutedMLP(self.shared_out[0].in_features,len(JOINTS))
        self.register_buffer('routes',torch.tensor(ROUTES),persistent=False)

    def encode(self,inputs,mask,tasks):
        body=self.routes.index_select(0,tasks)
        original=inputs['current_state']
        h=original+self.states(original,body).to(original.dtype)
        h=h*mask[:,0,None,:62]
        state=h[:,-1].contiguous()
        prefix=self.base.add_vlm_state(dict(inputs,current_state=h),state)
        _,memories=self.base.encode_prefix(prefix)
        return state,memories,self.base.action_prefix_mask(prefix),body

    def velocity(self,x,t,mask,ctx):
        state,memories,prefix_mask,body=ctx
        h=self.base.action_head(x,state,t,memories,prefix_mask,mask)
        v=self.shared_out(h)
        # A hand adapter cannot write either arm's XYZ/rotation coordinates.
        fingers=self.hands(h,body)
        return v+torch.cat([torch.zeros_like(v[...,:9]),fingers[...,:20],
                            torch.zeros_like(v[...,29:38]),fingers[...,20:],
                            torch.zeros_like(v[...,62:])],dim=-1)

    def forward(self,inputs,actions,mask,tasks):
        ctx=self.encode(inputs,mask,tasks)
        noise=torch.randn_like(actions)*mask
        # Preserve the checkpoint's pi05 noise schedule and velocity convention.
        q=torch.distributions.Beta(1.5,1.0).sample((len(tasks),))
        t=(1.-(.001+.999*q)).to(actions)
        alpha=t[:,None,None]
        x=((1.-alpha)*noise+alpha*actions)*mask
        pred=self.velocity(x,t,mask,ctx)
        groups,per_sample=group_errors(pred,actions-noise,mask)
        return per_sample.mean(),groups.detach(),per_sample.detach()

    @torch.inference_mode()
    def predict(self,inputs,mask,tasks,steps=10,noise=None):
        if self.training or steps<1:
            raise ValueError('Expected evaluation mode and a positive step count')
        ctx=self.encode(inputs,mask,tasks)
        state=ctx[0]
        if noise is None:
            noise=torch.randn(mask.shape,device=state.device,dtype=state.dtype)
        assert noise.shape==mask.shape
        from posttrain.flow import integrate
        return integrate(noise,mask,steps,lambda x,t:self.velocity(x,t,mask,ctx))


def build(checkpoint=None, *, initial=INIT, device='cuda'):
    """On restart the multitask state dict is the sole source of weights."""
    import yaml, warnings
    from accelerate import init_empty_weights
    from posttrain.factory import build_policy
    torch.manual_seed(SEED)
    cfg_dir=Path(checkpoint) if checkpoint else Path(initial)
    cfg={k:yaml.safe_load(Path(f'pretrain/4b/config/{k}.yaml').read_text()) for k in ('model','training')}
    m=cfg['model']
    m.update(local_model_path='models/Qwen3.5-4B',
             load_weights=False,head_prediction=False,compile_backbone_norms=False)
    m.pop('head_normalization',None)
    t=cfg['training']
    t.update(action_flow_schedule='pi05_noise_beta',gradient_checkpointing=False,
             flow_repeats=1,flow_parallel_samples=1,checkpoint_flow_repeats=False,
             compute_discrete_loss=False,compute_subtask_loss=False,
             loss_weights=dict(action=1.,discrete=0.,subtask=0.),action_group_loss_weights=None)
    with warnings.catch_warnings(),init_empty_weights():
        warnings.simplefilter('ignore')
        net=build_policy(m,t)
        for seq in (net.action_head.state_in,net.vlm_state_projector):
            seq[0]=nn.Linear(62,seq[0].out_features,bias=seq[0].bias is not None)
    net.sft_state_token=net.joint58_rvq.state_token
    net.joint58_rvq=None
    if checkpoint is None:
        from safetensors.torch import load_file
        sd=load_file(str(cfg_dir/'model.safetensors'))
        for name in ('vlm_state_projector.0.weight','action_head.state_in.0.weight'):
            sd[name]=F.pad(sd[name],(0,4))
        ai='action_head.action_in.0.weight'
        ao='action_head.action_out.2.weight'
        sd[ai]=sd[ai].clone()
        sd[ai][:,58:62]=0
        sd[ao]=sd[ao].clone()
        nn.init.kaiming_uniform_(sd[ao][58:62],a=math.sqrt(5))
        net.load_state_dict(sd,strict=True,assign=True)
        model=MultiPolicy(net)
    else:
        model=MultiPolicy(net)
        from safetensors.torch import load_file
        sd=load_file(str(cfg_dir/'model.safetensors'))
        model.load_state_dict(sd,strict=True,assign=True)
    net.backbone.tie_weights()
    net.backbone.gradient_checkpointing_disable()
    net.backbone.config.use_cache=False
    assert not any(p.is_meta for p in model.parameters())
    assert not net.head_motion_conditioning and net.flow_repeats==1
    assert net.horizon==32 and net.action_dim==67 and net.action_flow_schedule=='pi05_noise_beta'
    return model.to(device)


