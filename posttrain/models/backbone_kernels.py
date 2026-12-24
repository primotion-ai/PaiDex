"""Fuse native Qwen normalization expressions without replacing their parameters."""
from types import MethodType
import torch
import torch.nn.functional as F


def zero_centered_norm(x, weight, eps):
    a = x.float()
    a = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + eps)
    return (a * (1.0 + weight.float())).to(x.dtype)


def gated_norm(x, gate, weight, eps):
    a = x.float()
    a = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + eps)
    a = weight * a.to(x.dtype)
    return (a * F.silu(gate.float())).to(x.dtype)


_compiled = {}


def compiled_norm(kind, *args):
    if kind not in _compiled:
        fn = {"zero_centered": zero_centered_norm, "gated": gated_norm}[kind]
        _compiled[kind] = torch.compile(fn, dynamic=True, fullgraph=True,
                                       options={"emulate_precision_casts": True})
    return _compiled[kind](*args)


def aligned_weight(weight):
    # ZeRO parameter views can begin eight bytes into their shared buffer.
    return weight.clone() if weight.is_cuda and weight.data_ptr() % 16 else weight


def enable_compiled_backbone_norms(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated

    def norm_forward(self, x):
        # Keep the compiled graph for gradient-enabled training only. Loss
        # validation and open-loop inference share this model but can introduce
        # different strides, grad modes and batch shapes into Dynamo's cache.
        # Native Qwen math preserves the same weights and normalization formula.
        if not x.is_cuda or not torch.is_grad_enabled():
            return self._native_norm_forward(x)
        return compiled_norm("zero_centered", x, aligned_weight(self.weight), self.eps)

    def gated_forward(self, x, gate):
        if not x.is_cuda or not torch.is_grad_enabled():
            return self._native_norm_forward(x, gate)
        return compiled_norm("gated", x, gate, aligned_weight(self.weight), self.variance_epsilon)

    for module in model.modules():
        if hasattr(module, "_native_norm_forward"):
            continue
        if isinstance(module, Qwen3_5RMSNorm):
            module._native_norm_forward = module.forward
            module.forward = MethodType(norm_forward, module)
        elif isinstance(module, Qwen3_5RMSNormGated):
            module._native_norm_forward = module.forward
            module.forward = MethodType(gated_forward, module)
