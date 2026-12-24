"""Functional XR1 layer for sharing one compiled graph across all 36 layers."""

import torch
from torch.nn import functional as F


def mot_layer(x, memory, timestep, context, weights, heads):
    table, n1, n2, qkv_weight, qkv_bias, kv_weight, q_norm, k_norm, out_weight, gate, up, down = weights
    shift1, scale1, gate1, shift2, scale2, gate2 = (table[None] + timestep).chunk(6, 1)
    z = F.rms_norm(x, (x.shape[-1],), n1, 1e-6) * (1 + scale1) + shift1
    b, s, width = x.shape
    dim = width // heads
    q, k, v = F.linear(z, qkv_weight, qkv_bias).reshape(b, s, 3, heads, dim).unbind(2)
    mk, mv = F.linear(memory, kv_weight).reshape(b, memory.shape[1], 2, heads, dim).unbind(2)
    q = F.rms_norm(q, (dim,), q_norm, 1e-6).transpose(1, 2)
    k = F.rms_norm(k, (dim,), k_norm, 1e-6).transpose(1, 2)
    mk = F.rms_norm(mk, (dim,), k_norm, 1e-6).transpose(1, 2)
    cos, sin, prefix_cos, prefix_sin, mask = context

    def rotate(y, c, sn):
        left, right = y.chunk(2, -1)
        return y * c + torch.cat([-right, left], -1) * sn

    q, k, mk = rotate(q, cos, sin), rotate(k, cos, sin), rotate(mk, prefix_cos, prefix_sin)
    k = torch.cat([mk, k], -2)
    v = torch.cat([mv.transpose(1, 2), v.transpose(1, 2)], -2)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
    x = x + gate1 * F.linear(y.transpose(1, 2).reshape(b, s, width), out_weight)
    z = F.rms_norm(x, (width,), n2, 1e-6) * (1 + scale2) + shift2
    return x + gate2 * F.linear(F.silu(F.linear(z, gate)) * F.linear(z, up), down)


_compiled = None


def compiled_mot_layer(*args):
    global _compiled
    if _compiled is None:
        _compiled = torch.compile(
            mot_layer, dynamic=True, fullgraph=True,
            options={"emulate_precision_casts": True},
        )
    return _compiled(*args)


def layer_weights(layer):
    attention = layer.attn
    weights = (
        layer.adaln_table, layer.norm1.weight, layer.norm2.weight,
        attention.qkv.weight, attention.qkv.bias, attention.memory_kv.weight,
        attention.q_norm.weight, attention.k_norm.weight, attention.out.weight,
        layer.gate.weight, layer.up.weight, layer.down.weight,
    )
    # ZeRO-1 exposes views into a flat BF16 buffer. Their starts need not
    # satisfy the vector alignment assumed for compiled parameter inputs.
    # clone() keeps the autograd link to each original optimizer parameter.
    return tuple(w.clone() if w.is_cuda and w.data_ptr() % 16 else w for w in weights)
