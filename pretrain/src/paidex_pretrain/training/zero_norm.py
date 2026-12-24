"""One finite/global norm reduction for BF16 ZeRO-1 optimizer partitions."""

import torch
import torch.distributed as dist


def squared_norm(gradients, device):
    gradients = [g.detach() for g in gradients if g is not None]
    if not gradients:
        return torch.zeros((), device=device, dtype=torch.float64)
    norms = torch._foreach_norm(gradients, 2, dtype=torch.float64)
    return torch.stack(norms).square().sum()


def enable_fast_zero1_norm(optimizer, validate_steps=0):
    if optimizer.partition_gradients or optimizer.cpu_offload or optimizer.has_moe_layers:
        raise ValueError("Fast norm requires ZeRO-1 without offload or MoE")
    if optimizer.model_parallel_group is not None or optimizer.dtype != torch.bfloat16:
        raise ValueError("Fast norm requires BF16 data parallelism only")
    original_norm = optimizer.scaled_global_norm
    checked = {"norm": None, "validations": 0}

    def check_overflow(partition_gradients=True):
        groups = list(optimizer.averaged_gradients.values())
        total = squared_norm([g for group in groups for g in group], optimizer.device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=optimizer.dp_process_group)
        norm = total.sqrt()
        finite = bool(torch.isfinite(norm))
        if finite and checked["validations"] < validate_steps:
            reference = original_norm()
            torch.testing.assert_close(norm.float(), reference.float(), atol=1e-4, rtol=1e-5)
            print(f"Fast ZeRO norm verified: {float(norm):.8g} / {float(reference):.8g}", flush=True)
            checked["validations"] += 1
        checked["norm"] = norm
        optimizer.overflow = not finite

    def scaled_global_norm(norm_type=2):
        if norm_type != 2 or checked["norm"] is None:
            raise RuntimeError("Gradient overflow check must precede global norm access")
        return checked["norm"]

    optimizer.check_grad_overflow = True
    optimizer.check_overflow = check_overflow
    optimizer.scaled_global_norm = scaled_global_norm
