"""MoT action expert adapted from Xiaomi XR1 (Apache-2.0).

Uses sequential action self-attention and alternating VLM cross-attention,
with timestep AdaLN, gated SwiGLU,
state/sink tokens and flow matching. Last-layer visual/language memories
alternate across blocks. A learned bridge replaces
Qwen3-VL cache coupling because Qwen3.5 recurrent layers have no token KV.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


class Projector(nn.Sequential):
    def __init__(self, source, target):
        super().__init__(
            nn.Linear(source, target, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(target, target, bias=False),
        )


def rope(x, positions):
    dim = x.shape[-1]
    inv = 10000 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions[:, None, :, None].float() * inv
    angle = torch.cat([angle, angle], -1)
    left, right = x.chunk(2, -1)
    rotated = torch.cat([-right, left], -1)
    return x * angle.cos().to(x.dtype) + rotated * angle.sin().to(x.dtype)


def rotate_with_factors(x, cos, sin):
    left, right = x.chunk(2, -1)
    return x * cos + torch.cat([-right, left], -1) * sin


def attention_context(prefix_mask, action_mask, head_dim, dtype, visible_prefix=None):
    b, s = action_mask.shape
    prefix_positions = prefix_mask.long().cumsum(-1) - 1
    positions = prefix_mask.sum(-1)[:, None] + torch.arange(s, device=prefix_mask.device)[None]
    inv = 10000 ** (-torch.arange(0, head_dim, 2, device=prefix_mask.device).float() / head_dim)
    factors = []
    for p in (positions, prefix_positions):
        angle = p[:, None, :, None].float() * inv
        angle = torch.cat([angle, angle], -1)
        factors.extend((angle.cos().to(dtype), angle.sin().to(dtype)))
    own = torch.ones(s, s, device=prefix_mask.device, dtype=torch.bool).tril()[None].expand(b, -1, -1)
    own = own & action_mask[:, None, :]
    visible_prefix = prefix_mask if visible_prefix is None else visible_prefix
    mask = torch.cat([visible_prefix[:, None, :].expand(-1, s, -1), own], -1)[:, None]
    return (*factors, mask)


class SelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("MoT head dimension must be even")
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, context):
        b, s, w = x.shape
        q, k, v = self.qkv(x).reshape(b, s, 3, self.heads, -1).unbind(2)
        cos, sin, _, _, mask = context
        q = rotate_with_factors(self.q_norm(q).transpose(1, 2), cos, sin)
        k = rotate_with_factors(self.k_norm(k).transpose(1, 2), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2),
                                          attn_mask=mask[..., -s:], dropout_p=0.0)
        return self.out(y.transpose(1, 2).reshape(b, s, w))


class CrossAttention(nn.Module):
    def __init__(self, width, heads, memory_width):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.memory_kv = nn.Linear(memory_width, width * 2, bias=False)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, memory, context):
        b, s, w = x.shape
        q = self.q(x).reshape(b, s, self.heads, -1)
        k, v = self.memory_kv(memory).reshape(b, memory.shape[1], 2, self.heads, -1).unbind(2)
        cos, sin, pc, ps, mask = context
        q = rotate_with_factors(self.q_norm(q).transpose(1, 2), cos, sin)
        k = rotate_with_factors(self.k_norm(k).transpose(1, 2), pc, ps)
        visible = mask[..., :memory.shape[1]]
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=visible, dropout_p=0.0)
        # An absent modality contributes exactly zero, even with an all-masked row.
        y = y.masked_fill(~visible.any(-1, keepdim=True), 0)
        return self.out(y.transpose(1, 2).reshape(b, s, w))


class MoTLayer(nn.Module):
    def __init__(self, width, heads, memory_width):
        super().__init__()
        self.attn = SelfAttention(width, heads)
        self.cross_attn = CrossAttention(width, heads, memory_width)
        self.cross_norm = nn.RMSNorm(width, eps=1e-6)
        self.norm1 = nn.RMSNorm(width, eps=1e-6)
        self.norm2 = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(width, width * 4, bias=False)
        self.up = nn.Linear(width, width * 4, bias=False)
        self.down = nn.Linear(width * 4, width, bias=False)
        self.adaln_table = nn.Parameter(torch.randn(9, width) / math.sqrt(width))
        self.compile_forward = False

    def forward(self, x, memory, prefix_mask, action_mask, timestep, context=None):
        # The shared compiled training graph is validated with autograd. Its
        # inference specialization produced nonfinite outputs under ZeRO BF16
        # on real validation batches, while the same native layers were finite.
        # Keep the training optimization and use native math for evaluation and
        # action generation until that specialization is independently fixed.
        if self.compile_forward and torch.is_grad_enabled():
            from .mot_kernel import compiled_mot_layer, layer_weights
            if context is None:
                context = attention_context(prefix_mask, action_mask, x.shape[-1] // self.attn.heads, x.dtype)
            return compiled_mot_layer(x, memory, timestep, context, layer_weights(self), self.attn.heads)
        shift1, scale1, gate1, shiftc, scalec, gatec, shift2, scale2, gate2 = (
            self.adaln_table[None] + timestep
        ).chunk(9, 1)
        if context is None:
            context = attention_context(prefix_mask, action_mask, x.shape[-1] // self.attn.heads, x.dtype)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1, context)
        x = x + gatec * self.cross_attn(
            self.cross_norm(x) * (1 + scalec) + shiftc, memory, context
        )
        z = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.down(F.silu(self.gate(z)) * self.up(z))


class MoTActionHead(nn.Module):
    def __init__(
        self, action_dim, memory_width, width=1024, layers=36, heads=8, state_dim=None
    ):
        super().__init__()
        self.action_in = Projector(action_dim, width)
        self.state_in = Projector(state_dim or action_dim, width)
        self.action_out = Projector(width, action_dim)
        self.sink = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.time = nn.Sequential(
            nn.Linear(256, width, bias=False), nn.SiLU(), nn.Linear(width, width * 9)
        )
        self.layers = nn.ModuleList(
            [MoTLayer(width, heads, memory_width) for _ in range(layers)]
        )
        self.width = width
        self.precompute_context = True

    def forward(self, action, state, t, memories, prefix_mask, mask):
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(128, device=t.device).float() / 128
        )
        angle = t[:, None].float() * 1000 * frequencies
        time = self.time(
            torch.cat([angle.cos(), angle.sin()], -1).to(action.dtype)
        ).view(-1, 9, self.width)
        x = torch.cat(
            [
                self.sink.expand(action.shape[0], -1, -1),
                self.state_in(state[:, None]),
                self.action_in(action * mask),
            ],
            1,
        )
        token_mask = torch.cat(
            [
                torch.ones(action.shape[0], 2, dtype=torch.bool, device=action.device),
                mask.any(-1),
            ],
            -1,
        )
        if len(memories) != 1 or prefix_mask.ndim != 3 or prefix_mask.shape[1] != 2:
            raise ValueError("MoT requires one last-layer memory and [B, 2, L] visual/language masks")
        full_prefix = prefix_mask.any(dim=1)
        # Keep original sequence positions for both modalities; only visibility alternates.
        contexts = [
            attention_context(full_prefix, token_mask, self.width // self.layers[0].attn.heads,
                              x.dtype, visible_prefix=prefix_mask[:, modality])
            for modality in range(2)
        ]
        for i, layer in enumerate(self.layers):
            context = contexts[i % 2] if self.precompute_context else attention_context(
                full_prefix, token_mask, self.width // layer.attn.heads, x.dtype,
                visible_prefix=prefix_mask[:, i % 2],
            )
            x = layer(x, memories[0], full_prefix, token_mask, time, context)
        return self.action_out(x[:, 2:])
