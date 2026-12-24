"""Eight noise/time draws per real window, sharing one visual-language prefix."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from posttrain.adapters.bench2dex.mt_model import group_errors

REPEATS=8
def expand(x,n):
    return x.repeat(n,*([1]*(x.ndim-1))) if n>1 else x

class RepeatedFlow(nn.Module):
    def __init__(self,policy,repeats=REPEATS,parallel=REPEATS,expert_gc=False,llm_gc=False):
        super().__init__()
        assert 1<=parallel<=repeats and repeats%parallel==0
        self.policy=policy
        self.repeats=repeats
        self.parallel=parallel
        self.expert_gc=expert_gc
        if llm_gc:
            policy.base.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            assert policy.base.backbone.is_gradient_checkpointing

    def predict_group(self,x,t,mask,ctx):
        state,memories,prefix,body=ctx
        k=self.parallel
        expanded=(expand(state,k),[expand(m,k) for m in memories],expand(prefix,k),expand(body,k))
        return self.policy.velocity(x,t,mask,expanded)

    def forward(self,inputs,actions,mask,tasks):
        ctx=self.policy.encode(inputs,mask,tasks)
        B=len(tasks)
        beta=torch.distributions.Beta(1.5,1.0)
        masks=expand(mask,self.parallel)
        targets=expand(actions,self.parallel)
        group_sums=[]
        per_sums=[]
        for offset in range(0,self.repeats,self.parallel):
            noises,times=[],[]
            for _ in range(self.parallel):
                noises.append(torch.randn_like(actions)*mask)
                times.append((1.-(.001+.999*beta.sample((B,)))).to(actions))
            noise,t=torch.cat(noises),torch.cat(times)
            alpha=t[:,None,None]
            x=((1.-alpha)*noise+alpha*targets)*masks
            if self.expert_gc and self.training:
                v=checkpoint(self.predict_group,x,t,masks,ctx,use_reentrant=False,preserve_rng_state=True)
            else:
                v=self.predict_group(x,t,masks,ctx)
            groups,per=group_errors(v,targets-noise,masks)
            group_sums.append(groups.detach().view(self.parallel,B,3).sum(0))
            per_sums.append(per.reshape(self.parallel,B).sum(0))
        per=torch.stack(per_sums).sum(0)/self.repeats
        return per.mean(),torch.stack(group_sums).sum(0)/self.repeats,per.detach()

