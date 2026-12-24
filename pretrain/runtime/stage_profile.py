"""Short-window profiler ranges; no tensor/gradient hooks or semantic changes."""
import functools,json
from pathlib import Path
import torch
active=False
profile_context={}

def wrap(obj,name,label):
 original=getattr(obj,name)
 @functools.wraps(original)
 def call(*a,**kw):
  if not active:return original(*a,**kw)
  with torch.profiler.record_function(label):return original(*a,**kw)
 setattr(obj,name,call)

def tag(module,label):
 stack=[]
 def before(mod,args):
  ctx=torch.profiler.record_function('paidex.stage.'+label) if active else None
  stack.append(ctx)
  if ctx is not None:ctx.__enter__()
 def after(mod,args,result):
  ctx=stack.pop()
  if ctx is not None:ctx.__exit__(None,None,None)
 module.register_forward_pre_hook(before)
 module.register_forward_hook(after,always_call=True)

def install(policy,engine):
 def capture_policy(mod,args,kwargs):
  if active:
   profile_context.clear()
   c=kwargs.get('conditioned')
   if c is not None:profile_context.update(batch=int(c['input_ids'].shape[0]),conditioned_prefix_tokens=int(c['input_ids'].shape[1]),rvq_suffix_tokens=64,flow_repeats=policy.flow_repeats)
 def capture_expert(mod,args):
  if active and len(args)>3:
   profile_context['expert_memory_shape']=list(args[3][0].shape)
   profile_context['expert_memory_count']=len(args[3])
   profile_context['expert_calls']=profile_context.get('expert_calls',0)+1
 policy.register_forward_pre_hook(capture_policy,with_kwargs=True)
 policy.action_head.register_forward_pre_hook(capture_expert)
 tag(policy,'policy_loss')
 tag(policy.backbone.model.visual,'vision')
 tag(policy.backbone.model.language_model,'language')
 for layer in policy.backbone.model.language_model.layers:tag(layer,'language')
 tag(policy.action_head,'action_expert')
 rvq=policy.joint58_rvq
 wrap(rvq,'targets','paidex.stage.rvq_label_total')
 wrap(rvq,'loss','paidex.stage.rvq_ce')
 original=rvq.get_codec
 @functools.wraps(original)
 def codec(*a,**kw):
  c=original(*a,**kw)
  if not getattr(c,'_stage_profile_installed',False):
   for hand in c.model.hands:
    tag(hand.encoder,'codec_encoder');tag(hand.rvq.rvq,'codec_rvq');tag(hand.decoder,'codec_decoder')
   c._stage_profile_installed=True
  return c
 rvq.get_codec=codec
 wrap(engine,'backward','paidex.phase.backward')
 wrap(engine,'step','paidex.phase.optimizer')

def summarize(trace,path):
 events=trace.events();mapping={}
 def ancestors(e):
  a=[]
  while e is not None:a.append(e);e=e.cpu_parent
  return a
 def stage(chain):
  for p in chain:
   if p.name.startswith('paidex.stage.'):return p.name.split('paidex.stage.',1)[1]
  return None
 for e in events:
  seq=getattr(e,'sequence_nr',-1)
  if seq is not None and seq>=0:
   a=ancestors(e)
   if not any(p.name=='paidex.phase.backward' or p.name.startswith('autograd::engine::evaluate_function:') for p in a):
    label=stage(a)
    if label:mapping[(e.thread,seq)]=label
 totals={};details=[];seen=0
 for e in events:
  kernels=getattr(e,'kernels',[])
  if not kernels or e.name=='Activity Buffer Request':continue
  chain=ancestors(e);phase='forward'
  if any(p.name=='paidex.phase.optimizer' for p in chain):phase='optimizer'
  elif any(p.name=='paidex.phase.backward' or p.name.startswith('autograd::engine::evaluate_function:') for p in chain):phase='backward'
  label=stage(chain);recompute=phase=='backward' and label is not None
  if phase=='backward' and label is None:
   for p in chain:
    seq=getattr(p,'sequence_nr',-1);thread=getattr(p,'fwd_thread',None)
    label=mapping.get((thread,seq))
    if label:break
  label=label or 'other'
  for k in kernels:
   group='communication' if any(t in k.name.lower() for t in ['nccl','allreduce','allgather','reducescatter']) else label
   key=phase+'/'+('recompute/' if recompute and group!='communication' else '')+group
   totals[key]=totals.get(key,0.)+k.duration/1000;seen+=1
   details.append(dict(group=key,kernel=k.name,ms=k.duration/1000,cpu=e.name,seq=getattr(e,'sequence_nr',-1),parents=[p.name for p in chain[:10]]))
 report=dict(context=dict(profile_context),semantics='GPU kernel duration sum by rank0 profiler correlation; not critical-path wall time; communication can overlap',kernel_count=seen,gpu_ms=totals,top_kernels=sorted(details,key=lambda x:x['ms'],reverse=True)[:40],unattributed_ms=sum(v for k,v in totals.items() if k.endswith('/other')))
 Path(path).write_text(json.dumps(report,indent=2));return report

_transfer_events=None

def install_transfer():
 import accelerate.data_loader as loader
 original=loader.send_to_device
 @functools.wraps(original)
 def send(*args,**kwargs):
  global _transfer_events
  begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
  begin.record();result=original(*args,**kwargs);end.record();_transfer_events=(begin,end)
  return result
 loader.send_to_device=send

def transfer_seconds():
 if _transfer_events is None:return 0.
 return _transfer_events[0].elapsed_time(_transfer_events[1])/1000
