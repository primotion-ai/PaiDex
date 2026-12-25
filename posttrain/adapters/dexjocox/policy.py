import os,yaml,torch,json,warnings
from pathlib import Path
from accelerate import init_empty_weights
from posttrain.factory import build_policy
from posttrain.data.processor import build_processor
from posttrain.dexjocox_inputs import DexJoCoXCollator
from posttrain.adapters.dexjocox.native import install
from safetensors.torch import load_file
root=Path(__file__).resolve().parents[3]
ck=Path(os.environ.get('CKPT',root/'weights/4b'))
cfg={k:yaml.safe_load((root/'pretrain/4b/config'/f'{k}.yaml').read_text()) for k in ('model','training')}
cfg['model']['local_model_path']=str(root/cfg['model']['local_model_path'])
m,t=cfg['model'],cfg['training']
m.update(load_weights=False,head_prediction=False,compile_backbone_norms=False)
m.pop('head_normalization',None)
t.update(gradient_checkpointing=True,flow_repeats=1,flow_parallel_samples=1,checkpoint_flow_repeats=False,compute_discrete_loss=False,compute_subtask_loss=False,loss_weights=dict(action=1.,discrete=0.,subtask=0.),action_group_loss_weights=None,action_flow_schedule='pi05_noise_beta')
def model(resume=None, *, device='cuda', initial=ck):
 with warnings.catch_warnings(),init_empty_weights():
  warnings.simplefilter('ignore')
  net=build_policy(m,t)
 net.sft_state_token=net.joint58_rvq.state_token
 net.joint58_rvq=None
 if not resume:
  sd=load_file(str(Path(initial)/'model.safetensors'))
  print('strict load',net.load_state_dict(sd,strict=True,assign=True),len(sd),flush=True)
 install(net)
 if resume:net.load_state_dict(load_file(str(resume/'model.safetensors')),strict=True,assign=True)
 net.backbone.tie_weights();net.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False});net.backbone.config.use_cache=False
 assert not any(p.is_meta for p in net.parameters())
 lang=net.backbone.model.language_model
 visual=net.backbone.model.visual
 for module in net.backbone.modules():
  if hasattr(module,"gradient_checkpointing"): module.gradient_checkpointing=False
 lang.gradient_checkpointing=True
 for layer in lang.layers:layer.gradient_checkpointing=True
 active=[i for i,layer in enumerate(lang.layers) if layer.gradient_checkpointing and callable(layer._gradient_checkpointing_func)]
 assert active==list(range(32))
 assert not any(getattr(module,"gradient_checkpointing",False) for module in visual.modules())
 assert not net.checkpoint_flow_repeats and not any(getattr(module,"gradient_checkpointing",False) for module in net.action_head.modules())
 print('GC placement',active,'vision=0 action=0','flow',net.flow_repeats,net.flow_parallel_samples,flush=True)
 if resume: return net.eval().to(device)
 if device=='cpu':return net.eval()
 net.to(device).train()
 for p in net.parameters():
  if p.requires_grad:p.data=p.data.float()
 return net
def collator():return DexJoCoXCollator(build_processor(m),1024,3,256)
