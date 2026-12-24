import copy,torch
from torch import nn
from torch.nn import functional as F
DIMS={'allegro':(16,16),'inspire':(12,6),'leap':(16,16),'linkerhand_l20':(21,16),'sharpa_wave':(22,22),'wuji':(20,20),'xhand':(12,12)}
from posttrain.adapters.dexjocox.slots import indices
def layout(src,base):
 # Reserve anatomical positions. A second recipient gets a distinct spare slot.
 assert min(src)>=0 and max(src)<min(58,base)
 width=max(base,len(src))
 free=iter(sorted(set(range(width))-set(src)))
 used=set();dest=[];origin=list(range(width))
 for j in src:
  k=j if j not in used else next(free)
  used.add(k);dest.append(k);origin[k]=j
 assert len(used)==len(src) and max(origin)<base
 return dest,origin
def prepare(m,src,out):
 layer,axis=(m[2],0) if out else (m[0],1)
 dest,origin=layout(src,layer.weight.size(axis))
 idx=torch.tensor(origin,device='cpu')
 layer.weight=nn.Parameter(layer.weight.detach().index_select(axis,idx))
 layer.out_features,layer.in_features=layer.weight.shape
 if out and layer.bias is not None:
  layer.bias=nn.Parameter(layer.bias.detach().index_select(0,idx))
 # Reconstructed deterministically on resume, even inside init_empty_weights.
 m.register_buffer('native_slots',torch.tensor(dest,device='cpu'),persistent=False)
 m.register_buffer('valid',torch.tensor([i in dest for i in range(len(origin))],device='cpu'),persistent=False)
class Bank(nn.Module):
 def __init__(self,template,role):
  super().__init__()
  self.output=role=='out'
  self.widths=[9+d[int(role!='state')] for d in DIMS.values()]
  self.stride=max(9+max(pair) for pair in DIMS.values())
  self.hands=nn.ModuleDict()
  for name,n in zip(DIMS,self.widths):
   m=copy.deepcopy(template)
   src=indices(name,role!='state')
   assert len(src)==2*n
   prepare(m,src,self.output)
   self.hands[name]=m
 def forward(self,x):
  values=[]
  for a,n,m in zip(x.split(self.counts,0),self.widths,self.hands.values()):
   if self.output:
    full=m(a).masked_fill(~m.valid,0)
    y=F.pad(full.index_select(-1,m.native_slots).unflatten(-1,(2,n)),(0,self.stride-n)).flatten(-2)
   else:
    compact=torch.cat([a[...,:n],a[...,self.stride:self.stride+n]],-1)
    full=a.new_zeros((*a.shape[:-1],m.valid.numel())).index_copy_(-1,m.native_slots,compact)
    y=m(full)
   values.append(y)
  return torch.cat(values,0)
def banks(net):
 a=net.action_head
 return net.vlm_state_projector,a.state_in,a.action_in,a.action_out
def install(net):
 a=net.action_head
 net.vlm_state_projector,a.state_in,a.action_in,a.action_out=[Bank(m,r) for m,r in zip(banks(net),['state','state','in','out'])]
 net.action_dim=62
 net.observation_width=62
 net.routing_banks=lambda: banks(net)
 net.native_loss=group_loss

def group_loss(pred,target,mask):
 err=(pred.float()-target.float()).square().masked_fill(~mask,0.)
 groups=([0,1,2,31,32,33],[*range(3,9),*range(34,40)],[*range(9,31),*range(40,62)])
 counts=torch.stack([mask[...,g].sum((1,2)) for g in groups],1)
 values=torch.stack([err[...,g].sum((1,2)) for g in groups],1)/counts.clamp_min(1)
 return (values.sum(1)/(counts>0).sum(1).clamp_min(1)).mean()
def skip_absent(net,counts):
 for name,count in zip(DIMS,counts):
  if not count:
   for b in banks(net):
    for p in b.hands[name].parameters():p.grad=None
