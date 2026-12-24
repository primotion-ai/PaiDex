"""Four independent contextual frame codecs: left wrist/fingers, right wrist/fingers."""
import torch
from torch import nn
from codebook.frame_model import FrameTokenizer

LOSS_VERSION='relative_wrist_absolute_joint4_equal_groups_v1'
PARTS=(('left_wrist',0,9,0),('left_fingers',9,29,0),('right_wrist',29,38,1),('right_fingers',38,58,1))

def masked_mse(pred,target,valid):
    return (pred.float()-target.float()).masked_fill(~valid,0).square().sum()/valid.sum().clamp_min(1)

class SplitTokenizer(nn.Module):
    def __init__(self,architecture):
        super().__init__()
        assert architecture['action_dim']==58 and architecture['codec_type']=='temporal_grouped_wrist_finger4_v1'
        assert architecture.get('action_mode')=='relative_wrist_t0'
        self.ratio=architecture['compression_ratio'];self.latents=32//self.ratio
        self.levels=architecture['rvq']['num_quantizers']
        self.parts=nn.ModuleList([FrameTokenizer(dict(architecture,action_dim=b-a)) for _,a,b,_ in PARTS])
    def codebooks(self):
        return [layer for part in self.parts for layer in part.rvq.rvq.layers]
    def forward(self,x,state,mask):
        types=torch.zeros(len(x),device=x.device,dtype=torch.long)
        ys=[];ids=[];commits=[];pos=[];rot=[];joint=[]
        for (name,a,b,_),model in zip(PARTS,self.parts):
            target=x[...,a:b];valid=mask[...,a:b];obs=state[:,None,a:b]
            h=model.encoder(target,None,obs,types)
            # Contextual features are pooled only within each consecutive time group.
            active_frames=valid.all(-1).reshape(len(x),self.latents,self.ratio)
            grouped=h.reshape(len(x),self.latents,self.ratio,-1)
            weights=active_frames.to(h.dtype)
            h=(grouped*weights[...,None]).sum(2)/weights.sum(2).clamp_min(1)[...,None]
            active=active_frames.any(-1)
            z,index,commit=model.rvq.rvq(h.float(),mask=active)
            index=index.masked_fill(~active[:,:,None],0)
            from_ids=model.rvq.get_output_from_indices(index)
            z=torch.where(active[:,:,None],z,from_ids.detach())
            y=model.decoder(z.repeat_interleave(self.ratio,dim=1),target_length=32,obs_state=obs,robot_type_id=types)
            ys.append(y);ids.append(index);commits.append(commit.mean())
            if name.endswith('wrist'):
                pos.append(masked_mse(y[...,:3],target[...,:3],valid[...,:3]))
                rot.append(masked_mse(y[...,3:],target[...,3:],valid[...,3:]))
            else:joint.append(masked_mse(y,target,valid))
        groups=torch.stack((sum(pos),sum(rot),sum(joint)))
        self.last_group_mses=groups.detach()
        # Preserve original per-hand xyz/rotation/joint weighting; average two commitments per hand.
        return torch.cat(ys,-1),torch.cat(ids,-1),groups.sum()/3,sum(commits)/2
    @torch.no_grad()
    def encode(self,x,state,mask):
        return self.forward(x,state,mask)[1]
    @torch.no_grad()
    def decode(self,ids,state):
        if ids.shape!=(len(state),self.latents,4*self.levels):raise ValueError('Expected [B,32/compression_ratio,4*RVQ_levels]')
        types=torch.zeros(len(state),device=state.device,dtype=torch.long);ys=[]
        for i,((_,a,b,_),model) in enumerate(zip(PARTS,self.parts)):
            z=model.rvq.get_output_from_indices(ids[...,i*self.levels:(i+1)*self.levels])
            ys.append(model.decoder(z.repeat_interleave(self.ratio,dim=1),target_length=32,obs_state=state[:,None,a:b],robot_type_id=types))
        return torch.cat(ys,-1)
