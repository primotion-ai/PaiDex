"""Unmasked MAE encoder, matching Meta's ViT-L/16 pretraining checkpoint.

Architecture and positional interpolation follow facebookresearch/mae.
No reconstruction decoder, random patch masking or token shuffling at inference.
"""
from functools import partial
import math
import torch
from torch import nn
from torch.nn import functional as F
from timm.layers import PatchEmbed
from timm.models.vision_transformer import Block


def interpolate_position(position, side):
    old = math.isqrt(position.shape[1]-1)
    if old*old != position.shape[1]-1:
        raise ValueError('MAE checkpoint requires a square positional grid')
    if old == side:
        return position
    patches = position[:, 1:].reshape(1, old, old, position.shape[-1]).permute(0, 3, 1, 2)
    patches = F.interpolate(patches, size=(side, side), mode='bicubic', align_corners=False)
    return torch.cat((position[:, :1], patches.permute(0, 2, 3, 1).flatten(1, 2)), dim=1)


class MAEImageEncoder(nn.Module):
    def __init__(self, image_size=448, patch_size=16, width=1024, depth=24, heads=16):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(image_size, patch_size, 3, width)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches+1, width), requires_grad=False)
        self.blocks = nn.ModuleList([Block(width, heads, mlp_ratio=4, qkv_bias=True, norm_layer=norm) for _ in range(depth)])
        self.norm = norm(width)

    def forward_features(self, image):
        x = self.patch_embed(image) + self.pos_embed[:, 1:]
        cls = (self.cls_token+self.pos_embed[:, :1]).expand(len(x), -1, -1)
        x = torch.cat((cls, x), dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return {'x_norm_patchtokens': x[:, 1:]}


def load_mae_encoder(checkpoint):
    try:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    except RuntimeError as e:
        if 'mmap' not in str(e):
            raise
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model')
    if not isinstance(state, dict):
        raise ValueError('Expected official MAE pretraining model mapping')
    state = {k:v for k,v in state.items() if not k.startswith('decoder_') and k != 'mask_token'}
    state['pos_embed'] = interpolate_position(state['pos_embed'], 448//16)
    model = MAEImageEncoder()
    model.load_state_dict(state, strict=True)
    return model


def load_mae_variant(checkpoint, kind):
    try:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    except RuntimeError as error:
        if 'mmap' not in str(error):raise
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model', payload)
    if not isinstance(state, dict):raise ValueError('Invalid MAE weights')
    state = {k:v for k,v in state.items() if not k.startswith('decoder_') and k != 'mask_token'}
    native_tokens = 785 if kind == 'mae_longseq' else 197
    if tuple(state['pos_embed'].shape) != (1,native_tokens,1024):raise ValueError('Unexpected native MAE positional grid')
    state['pos_embed'] = interpolate_position(state['pos_embed'], 28)
    model = MAEImageEncoder()
    model.load_state_dict(state, strict=True)
    return model
