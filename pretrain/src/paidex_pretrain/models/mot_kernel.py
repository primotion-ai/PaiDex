"""Functional XR1 layer for sharing one compiled graph across all 36 layers."""

import torch
from torch.nn import functional as F


def mot_layer(x, memory, timestep, context, weights, heads):
    (table, n1, nc, n2, qkvw, qkvb, sqn, skn, sow,
     cqw, cqb, ckvw, cqn, ckn, cow, gate, up, down) = weights
    shift1, scale1, gate1, shiftc, scalec, gatec, shift2, scale2, gate2 = (table[None] + timestep).chunk(9, 1)
    b, s, width = x.shape
    dim = width // heads
    cos, sin, pc, ps, mask = context
    def rotate(y, c, sn):
        left, right = y.chunk(2, -1)
        return y * c + torch.cat([-right, left], -1) * sn
    def norm(y, weight):
        return F.rms_norm(y, (dim,), weight, 1e-6).transpose(1, 2)
    z = F.rms_norm(x, (width,), n1, 1e-6) * (1 + scale1) + shift1
    q, k, v = F.linear(z, qkvw, qkvb).reshape(b, s, 3, heads, dim).unbind(2)
    q, k = rotate(norm(q, sqn), cos, sin), rotate(norm(k, skn), cos, sin)
    y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=mask[..., -s:], dropout_p=0.0)
    x = x + gate1 * F.linear(y.transpose(1, 2).reshape(b, s, width), sow)
    z = F.rms_norm(x, (width,), nc, 1e-6) * (1 + scalec) + shiftc
    q = F.linear(z, cqw, cqb).reshape(b, s, heads, dim)
    k, v = F.linear(memory, ckvw).reshape(b, memory.shape[1], 2, heads, dim).unbind(2)
    q, k = rotate(norm(q, cqn), cos, sin), rotate(norm(k, ckn), pc, ps)
    visible = mask[..., :memory.shape[1]]
    y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=visible, dropout_p=0.0)
    y = y.masked_fill(~visible.any(-1, keepdim=True), 0)
    x = x + gatec * F.linear(y.transpose(1, 2).reshape(b, s, width), cow)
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
    attention, cross = layer.attn, layer.cross_attn
    weights = (
        layer.adaln_table, layer.norm1.weight, layer.cross_norm.weight, layer.norm2.weight,
        attention.qkv.weight, attention.qkv.bias, attention.q_norm.weight,
        attention.k_norm.weight, attention.out.weight,
        cross.q.weight, cross.q.bias, cross.memory_kv.weight,
        cross.q_norm.weight, cross.k_norm.weight, cross.out.weight,
        layer.gate.weight, layer.up.weight, layer.down.weight,
    )
    # ZeRO-1 exposes views into a flat BF16 buffer. Their starts need not
    # satisfy the vector alignment assumed for compiled parameter inputs.
    # clone() keeps the autograd link to each original optimizer parameter.
    return tuple(w.clone() if w.is_cuda and w.data_ptr() % 16 else w for w in weights)
