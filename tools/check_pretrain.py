"""Single-GPU joint training check on real Video32 rows. No checkpoints are saved."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] + [str(ROOT / "pretrain" / d) for d in ("src", "runtime", "rvq")]
from mae_ab_runtime import audit_optimizer, validate_phoenix_config, validate_variant, verify_joint_training
from newdata_release import Video32Dataset
from paidex_pretrain.data.collate import MultimodalCollator
from paidex_pretrain.data.processor import build_processor
from paidex_pretrain.training.activation_checkpointing import configure_qwen_checkpointing
from paidex_pretrain.training.train import build_optimizer, build_policy
from posttrain.flow import move


def optimizer_for(net, tc, params, offload):
    opt = build_optimizer(net, tc)
    audit_optimizer(net, opt)
    if not offload:
        for group in opt.param_groups:
            group.update(fused=True, foreach=False)
        return opt, {}
    # Retain FP32 master parameters and moments in host memory on a single GPU.
    masters = {id(p): torch.nn.Parameter(p.detach().to("cpu", torch.float32)) for p in params}
    groups = [dict(g, params=[masters[id(p)] for p in g["params"]], foreach=False, fused=False)
              for g in opt.param_groups]
    return torch.optim.AdamW(groups), masters


def update(net, params, batch, opt, masters, tc):
    net.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = net(**move(batch, "cuda"))
    loss = result["loss"]
    terms = result["losses"]
    if not torch.isfinite(loss) or not terms["discrete"].item() > 0:
        raise FloatingPointError("Invalid joint loss")
    torch.testing.assert_close(loss, terms["action"] + .01 * terms["discrete"])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, tc["clip_grad_norm"], error_if_nonfinite=True)
    if not norm.item() > 0:
        raise RuntimeError("Zero gradient norm")
    tracked = next(p for p in net.action_head.parameters()
                   if p.grad is not None and p.grad.norm().item() > 0)
    if masters:
        for p in params:
            if p.grad is not None:
                masters[id(p)].grad = p.grad.to("cpu", torch.float32)
        tracked = masters[id(tracked)]
    before = tracked.detach().clone()
    opt.step()
    with torch.no_grad():
        if masters:
            for p in params:
                w = masters[id(p)]
                if w.grad is not None:
                    p.copy_(w)
        delta = (tracked - before).abs().max().item()
    if not 0 < delta < float("inf"):
        raise RuntimeError("No finite update on the tracked action parameter")
    return dict(loss=loss.item(), action=terms["action"].item(), discrete=terms["discrete"].item(),
                grad_norm=norm.item(), fp32_delta=delta, peak_gib=torch.cuda.max_memory_allocated()/2**30)


def predict(net, mc, folder, cfg, raw):
    from paidex_pretrain.data.head_normalization import HeadNormalizer
    from paidex_pretrain.data.wrist_stepwise import StepwiseWristNormalizer
    from posttrain.adapters.pretrain.bridge import plan

    stats = json.loads((folder / "normalization.json").read_text())
    coll = MultimodalCollator(build_processor(mc), supervise_subtask=False, max_text_tokens=1024)
    bundle = (net.eval(), coll, StepwiseWristNormalizer(stats, "state"),
              StepwiseWristNormalizer(stats, "action"), HeadNormalizer(stats["head_motion"]))
    obs = dict(images={"front": np.asarray(raw["images"][0])}, state=raw["state"],
               instruction=raw["instruction"])
    with torch.inference_mode():
        for head, width in (("flow", 67), ("rvq", 58)):
            cfg["inference"]["head"] = head
            values, _, _ = plan(bundle, cfg, obs, 0, 42)
            if values.shape != (32, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {head} plan")
            print(head, values.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=("2b", "4b", "9b"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--stored-labels", action="store_true", help="Use embedded text without the SQLite overlay")
    parser.add_argument("--cpu-optimizer", action="store_true", help="BF16 model on GPU, FP32 AdamW on CPU")
    parser.add_argument("--predict", action="store_true", help="Also run both action heads after training")
    args = parser.parse_args()
    if Path.cwd() != ROOT or not torch.cuda.is_available():
        parser.error("Run from the repository root on a CUDA host")
    if min(args.indices) < 0 or len(args.indices) > 16:
        parser.error("Supply at most 16 nonnegative row indices")
    torch.set_num_threads(12 if args.cpu_optimizer else 4)
    cfg = yaml.safe_load((ROOT / "configs" / f"pretrain-{args.size}.yaml").read_text())
    folder = ROOT / "pretrain" / args.size / "config"
    mc, tc, dc = [yaml.safe_load((folder / f"{s}.yaml").read_text()) for s in ("model", "training", "data")]
    from posttrain.runtime import resolve_training
    resolve_training(tc, 1, stage="pretrain")
    torch.manual_seed(tc["seed"])
    if args.backbone:
        mc["local_model_path"] = str(args.backbone)
    if args.stored_labels:
        dc["video32_aligned_stream_overlay"] = None
    validate_variant(tc)
    validate_phoenix_config(mc, dc)
    manifest = args.manifest or Path(dc["data_root"]) / "manifests/train.jsonl"
    ds = Video32Dataset(manifest, folder / "normalization.json", dc)
    ds.shuffle_epoch = 0
    coll = MultimodalCollator(build_processor(mc), subtask_dropout=tc["subtask_dropout"],
                              supervise_subtask=False, max_text_tokens=dc["max_text_tokens"],
                              seed=tc["seed"], augmentation=dict(dc["augmentation"], camera_keys=dc["video_keys"]))
    batches = [coll([ds[i]]) for i in args.indices]
    net = build_policy(mc, tc).train()
    configure_qwen_checkpointing(net.backbone, tc)
    verify_joint_training(net)
    net.to(device="cuda", dtype=torch.bfloat16 if args.cpu_optimizer else torch.float32)
    params = [p for p in net.parameters() if p.requires_grad]
    opt, masters = optimizer_for(net, tc, params, args.cpu_optimizer)
    print("Trainable parameters", sum(p.numel() for p in params), flush=True)
    for index, batch in zip(args.indices, batches):
        metrics = update(net, params, batch, opt, masters, tc)
        print(json.dumps(dict(index=index, **metrics), allow_nan=False), flush=True)
    if args.predict:
        net.zero_grad(set_to_none=True)
        del opt, masters
        torch.cuda.empty_cache()
        predict(net, mc, folder, cfg, ds.read_raw(args.indices[0]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as metrics:
        os.environ["PAIDEX_METRICS_DIR"] = metrics
        main()
