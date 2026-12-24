"""Shared post-training engine. Run under torchrun from the repository root."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
from .config import load_config, adapter


def schedule(tc, update):
    peak, floor = tc["learning_rate"], tc["min_learning_rate"]
    warmup, total = tc["warmup_steps"], tc["max_steps"]
    if update <= warmup:
        return peak * update / warmup
    x = (update - warmup) / (total - warmup)
    return floor + (peak - floor) * (1 + math.cos(math.pi * x)) / 2


def export(module, out):
    """Atomic model-only export. Break aliases without dropping tied parameter names."""
    from safetensors.torch import save_file
    state = {}
    for name, x in module.state_dict().items():
        if not x.is_floating_point():
            raise ValueError(f"Unexpected state {name}")
        state[name] = x.detach().to("cpu", copy=True).contiguous()
    tmp = out / ".pending.safetensors"
    save_file(state, str(tmp))
    tmp.replace(out / "model.safetensors")


def objective(net, args):
    result = net(**args)
    return result["loss"] if isinstance(result, dict) else result[0]


def smoke_batches(cfg, api, kw, count):
    if hasattr(api, "smoke_batches"):
        batches = api.smoke_batches(kw["dataset"], count)
    else:
        ds, collate = kw["dataset"], kw["collate_fn"]
        indices = [(0, i) for i in range(count)] if cfg["benchmark"] == "bench2dex" else range(count)
        batches = [collate([ds[i]]) for i in indices]
    return dict(dataset=batches, batch_size=None)


def train(cfg, probe=False, *, smoke=False):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader
    from .flow import move

    api, tc = adapter(cfg), cfg["training"]
    world, rank, local = (int(os.environ[k]) for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    if world != tc["expected_world_size"]:
        raise ValueError(f"Expected {tc['expected_world_size']} processes, got {world}")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.set_num_threads(2)
    torch.manual_seed(tc["seed"])
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30), device_id=device)
    try:
        configs = [None] * world
        dist.all_gather_object(configs, cfg)
        if any(c != cfg for c in configs):
            raise ValueError("Ranks have different configurations")
        out = Path(cfg["output"])
        if not probe and rank == 0:
            out.mkdir(exist_ok=False, parents=True)
        dist.barrier()
        if tc.get("fla_conv_warmup", {}).get("enabled"):
            from .training.conv_warmup import warmup_fla_convolution
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path = (Path(tmp) if probe else out) / f"warmup-{rank}.json"
                report = warmup_fla_convolution(cfg["model"], tc, device, path)
                if not report or report["merged_keys"] < report["expected_keys"]:
                    raise RuntimeError("Incomplete FLA warmup")
        kw, val = api.batches(cfg, rank)
        if smoke:
            kw = smoke_batches(cfg, api, kw, tc["max_steps"])
        nw = tc["num_workers"]
        iterator = iter(DataLoader(**kw, num_workers=nw, pin_memory=True,
                                   prefetch_factor=tc["prefetch_factor"] if nw else None,
                                   multiprocessing_context="fork" if nw else None))
        net = api.build(cfg, device).train()
        params = [p for p in net.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        ddp = DistributedDataParallel(net, device_ids=[local], gradient_as_bucket_view=True,
                                      broadcast_buffers=False, bucket_cap_mb=128,
                                      find_unused_parameters=tc["find_unused_parameters"])
        opt = torch.optim.AdamW(params, lr=tc["learning_rate"], weight_decay=tc["weight_decay"],
                                betas=tuple(tc["adam_betas"]), foreach=False, fused=True)
        torch.manual_seed(tc.get("noise_seed", tc["seed"]) + rank)
        for i in range(1, tc["max_steps"] + 1):
            opt.zero_grad(set_to_none=False)
            lr = schedule(tc, i)
            for group in opt.param_groups:
                group["lr"] = lr
            args = move(api.inputs(next(iterator)), device)
            if "noise_seed" not in tc:
                torch.manual_seed(tc["seed"] + rank + i * 937)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(ddp, args)
            loss.backward()
            if hasattr(api, "after_backward"):
                api.after_backward(net, args)
            norm = torch.nn.utils.clip_grad_norm_(params, tc["clip_grad_norm"], error_if_nonfinite=True)
            stats = torch.stack([loss.detach(), norm.detach()])
            dist.all_reduce(stats)
            stats /= world
            if not torch.isfinite(stats).all():
                raise FloatingPointError("Nonfinite loss or norm")
            if smoke:
                tracked = next(p for p in reversed(params)
                               if p.grad is not None and p.numel() < 5_000_000 and p.grad.norm().item() > 0)
                before = tracked.detach().clone()
            if not probe:
                opt.step()
            record = dict(update=i, loss=stats[0].item(), grad_norm=stats[1].item(), lr=lr)
            if smoke:
                delta = (tracked.detach() - before).abs().max().item()
                if not 0 < delta < float("inf"):
                    raise RuntimeError("Expected a finite nonzero update")
                record.update(param_delta=delta, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
            if probe:
                if rank == 0:
                    print("Forward/backward only", record)
                return
            if val is not None and tc["eval_every"] and i % tc["eval_every"] == 0:
                net.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    torch.manual_seed(2026 + rank)
                    mse = torch.stack([objective(net, move(api.inputs(val[j]), device)) for j in range(4)]).mean()
                    dist.all_reduce(mse)
                    record["validation_loss"] = mse.item() / world
                net.train()
            if rank == 0:
                with (out/"metrics.jsonl").open("a") as log:
                    print(json.dumps(record, allow_nan=False), file=log)
                if i <= 5 or i % 50 == 0:
                    print(record, flush=True)
            if i % tc["checkpoint_every"] == 0 or i == tc["max_steps"]:
                if rank == 0:
                    export(api.weights(net) if hasattr(api, "weights") else net, out)
                dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    group = parser.add_mutually_exclusive_group()
    for flag in ("check", "prepare", "probe"):
        group.add_argument("--" + flag, action="store_true")
    group.add_argument("--smoke-output", type=Path, help="Run three single-GPU updates and export to a NEW directory")
    parser.add_argument("--smoke-initial", type=Path, help="Override the base checkpoint for this diagnostic only")
    args = parser.parse_args()
    if args.smoke_initial and not args.smoke_output:
        parser.error("--smoke-initial requires --smoke-output")
    cfg = load_config(args.config, worker_world=int(os.environ.get("WORLD_SIZE", "1")),
                      require_steps=not (args.check or args.prepare or args.probe or args.smoke_output))
    if cfg["stage"] != "posttrain":
        parser.error("For pretraining or RVQ use python -m posttrain.launch")
    if args.check:
        print(cfg["benchmark"], "configuration valid", cfg["training"]["expected_global_batch_size"])
    elif args.prepare:
        adapter(cfg).prepare(cfg)
    elif args.smoke_output:
        if int(os.environ.get("WORLD_SIZE", "0")) != 1:
            parser.error("Use torchrun --standalone --nproc-per-node=1 for the single-GPU check")
        cfg["output"] = str(args.smoke_output)
        if args.smoke_initial:
            cfg["initial_checkpoint"] = str(args.smoke_initial)
        cfg["training"].update(expected_world_size=1, max_steps=3, warmup_steps=1,
                               checkpoint_every=3, num_workers=0, eval_every=0,
                               fla_conv_warmup={"enabled": False})
        train(cfg, smoke=True)
    else:
        train(cfg, args.probe)


if __name__ == "__main__":
    main()
