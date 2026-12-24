"""Frozen image-mode MAE, V-JEPA and VGGT features for Paidex channel fusion."""
from pathlib import Path
import sys
import torch
from torch import nn

class FrozenExternalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kind=config['checkpoint_format'];self.image_size=448
        self.compute_dtype=getattr(torch,config.get('dtype','bfloat16'))
        self.microbatch_size=int(config.get('microbatch_size',4));self.width=int(config['feature_width'])
        if self.microbatch_size<1:raise ValueError('Invalid frozen encoder microbatch')
        if self.kind in ('mae_pretrain','mae_longseq','mae_ig3b'):
            from .mae_encoder import load_mae_encoder
            if self.kind=='mae_pretrain':self.visual=load_mae_encoder(config['checkpoint_path'])
            else:
                from .mae_encoder import load_mae_variant
                self.visual=load_mae_variant(config['checkpoint_path'],self.kind)
        else:
            pass
            from wam.encoder.external_sources import SourceContract
            from wam.encoder.multi_teacher_distillation.factories import build_vjepa2_1_large,build_vggt_omega
            package='app' if self.kind=='vjepa_image' else 'vggt_omega'
            source=SourceContract(path=config['vision_source'],package=package,expected_commit=config['vision_source_commit'])
            if self.kind=='vjepa_image':self.visual=build_vjepa2_1_large(source,config['checkpoint_path'])
            elif self.kind=='vggt_aggregator':
                teacher=build_vggt_omega(source,config['checkpoint_path']);self.visual=teacher.aggregator
            else:raise ValueError('Unknown external visual encoder')
        self.visual.to(dtype=self.compute_dtype)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1),persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1),persistent=False)
        self.requires_grad_(False);self.eval()
    def train(self,mode=True):return super().train(False)
    @torch.no_grad()
    def forward(self,pixels):
        if pixels.ndim!=4 or pixels.shape[1:]!=(3,448,448):raise ValueError('Expected current RGB [B,3,448,448]')
        result=[]
        for x in pixels.split(self.microbatch_size):
            with torch.autocast(x.device.type,dtype=self.compute_dtype,enabled=self.compute_dtype in (torch.float16,torch.bfloat16)):
                if self.kind=='vggt_aggregator':
                    layers,start=self.visual(x[:,None].to(self.compute_dtype));features=next(y for y in reversed(layers) if y is not None)[:,0,start:]
                else:
                    normalized=(x.float()-self.mean.float())/self.std.float()
                    if self.kind=='vjepa_image':features=self.visual(normalized.to(self.compute_dtype).unsqueeze(2))
                    else:features=self.visual.forward_features(normalized.to(self.compute_dtype))['x_norm_patchtokens']
            if features.shape[1:]!=(784,self.width):raise ValueError(f'Unexpected encoder feature shape {features.shape}')
            result.append(features)
        return torch.cat(result)
