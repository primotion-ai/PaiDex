"""Exact optimizer-update boundaries and metrics for accumulated training."""

import time
import torch
from accelerate.utils import GradientAccumulationPlugin

LOSS_NAMES = ("discrete", "action", "subtask")
GROUP_MSE_NAMES = ("xyz", "rotation", "joint")


def accumulation_plugin(config):
    return GradientAccumulationPlugin(
        num_steps=config["gradient_accumulation"],
        # Carry incomplete groups across epochs: each update has the same size.
        sync_with_dataloader=False,
        # DeepSpeed owns reduction boundaries. Its no_sync context disables
        # automatic loss/GAS scaling in the installed engine version.
        sync_each_batch=bool(config.get("deepspeed_config")),
    )


def deepspeed_backward_step(model, loss, sync_gradients, fast_norm, timings=None, stage_callback=None):
    """Let DeepSpeed scale loss once, then update only at an explicit boundary."""
    if model.inside_no_sync_ctxt:
        raise RuntimeError("DeepSpeed accumulation must not enter no_sync")
    model.set_gradient_accumulation_boundary(sync_gradients)
    if timings is not None: torch.cuda.synchronize()
    started = time.perf_counter()
    if stage_callback: stage_callback("backward_begin")
    model.backward(loss)
    if timings is not None:
        torch.cuda.synchronize()
        timings["backward"] = time.perf_counter() - started
    if stage_callback: stage_callback("backward_end")
    update_started = time.perf_counter()
    if not sync_gradients:
        return False
    if stage_callback: stage_callback("ds_optimizer_begin")
    if fast_norm:
        # The patched overflow/norm check runs before optimizer state changes.
        model.step()
        if timings is not None:
            torch.cuda.synchronize()
            timings["optimizer_and_clip"] = time.perf_counter() - update_started
        if stage_callback: stage_callback("ds_optimizer_end")
        return model.optimizer.overflow
    overflow = model.optimizer.has_overflow(partition_gradients=True)
    if not overflow:
        model.step()
    if timings is not None:
        torch.cuda.synchronize()
        timings["optimizer_and_clip"] = time.perf_counter() - update_started
    if stage_callback: stage_callback("ds_optimizer_end")
    return overflow


class AccumulationMetrics:
    """Accumulate detached microbatch means and counts until an update finishes."""

    def __init__(self, expected_microbatches):
        self.expected_microbatches = expected_microbatches
        self.packet = None
        self.microbatches = 0
        self.group_names = ()
        self.head_names = ()

    def add(self, result, batch):
        group = result.get("action_group_mse_unweighted")
        if group is not None and set(group) not in (set(GROUP_MSE_NAMES),set(GROUP_MSE_NAMES)|{'head'}):
            raise ValueError("Expected raw XYZ, rotation and joint MSE metrics")
        group_names = tuple(group) if group is not None else ()
        head_metrics = result.get('head_pose_metrics',{})
        head_names = tuple(head_metrics)
        if self.microbatches and (group_names != self.group_names or head_names != self.head_names):
            raise ValueError('Metric names changed within an accumulation group')
        self.group_names,self.head_names = group_names,head_names
        values = ([result["loss"].detach().float()]
            + [result["losses"][name].detach().float() for name in LOSS_NAMES]
            + [batch["subtask_keep"].sum().float(), batch["subtask_available"].sum().float(),
               result["loss"].detach().new_tensor(batch["action"].shape[0]).float(),
               result.get("action_mse_unweighted", result["losses"]["action"]).detach().float()])
        if group is not None:
            values.extend(group[name].detach().float() for name in self.group_names)
        values.extend(head_metrics[name].detach().float() for name in self.head_names)
        packet = torch.stack(values)
        if self.packet is not None and self.packet.shape != packet.shape:
            raise ValueError("Group MSE metrics changed within an accumulation group")
        self.packet = packet if self.packet is None else self.packet + packet
        self.microbatches += 1

    def finish(self, accelerator):
        if self.microbatches != self.expected_microbatches:
            raise RuntimeError(f"Expected {self.expected_microbatches} microbatches, got {self.microbatches}")
        packet = accelerator.reduce(self.packet, reduction="sum").cpu().tolist()
        divisor = accelerator.num_processes * self.microbatches
        result = dict(
            loss=packet[0] / divisor,
            action_mse_unweighted=packet[7] / divisor,
            losses={name:packet[i+1] / divisor for i,name in enumerate(LOSS_NAMES)},
            subtask_kept_global=int(packet[4]),
            subtask_available_global=int(packet[5]),
            global_batch_size=int(packet[6]),
            microbatches_per_update=self.microbatches,
        )
        if self.group_names:
            result["action_group_mse_unweighted"] = {
                name: packet[8 + index] / divisor
                for index, name in enumerate(self.group_names)
            }
        if self.head_names:
            result['head_pose_metrics'] = {name:packet[8+len(self.group_names)+i]/divisor for i,name in enumerate(self.head_names)}
            groups=result['action_group_mse_unweighted']
            result.update(head_flow_loss=groups['head'],hand_flow_loss=sum(groups[k] for k in GROUP_MSE_NAMES)/3)
            result.update(weighted_head_loss=.1*result['head_flow_loss'],weighted_hand_loss=.9*result['hand_flow_loss'])
        self.packet = None
        self.microbatches = 0
        return result
