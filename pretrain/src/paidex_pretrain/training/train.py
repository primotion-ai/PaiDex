import argparse
import gc
import json
import math
import time
import os
import faulthandler
import signal
from pathlib import Path
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
import torch
import yaml
from accelerate import Accelerator, DeepSpeedPlugin, FullyShardedDataParallelPlugin
from accelerate.utils import set_seed, DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from paidex_pretrain.data.dataset import EgoScaleDataset
from paidex_pretrain.data.image_dataset import ImageActionDataset
from paidex_pretrain.data.collate import MultimodalCollator
from paidex_pretrain.data.processor import build_processor
from paidex_pretrain.models.backbone import build_backbone
from paidex_pretrain.models.policy import PaidexPolicy
from .accumulation import accumulation_plugin, deepspeed_backward_step, AccumulationMetrics, LOSS_NAMES
from .rank_timing import RankTiming
from .checkpointing import save_training_checkpoint, load_training_checkpoint
from .activation_checkpointing import configure_qwen_checkpointing
from .update_timing import UpdateTiming


def read_config(path):
    return yaml.safe_load(Path(path).read_text())


def validate_dataset_expansion(previous, current):
    previous, current = Path(previous), Path(current)
    if json.loads((previous / "normalization.json").read_text()) != json.loads((current / "normalization.json").read_text()):
        raise ValueError("Dataset expansion changed normalization")
    old = json.loads((previous / "snapshot.json").read_text())
    new = json.loads((current / "snapshot.json").read_text())
    if old["data_root"] != new["data_root"] or old["policy"] != new["policy"]:
        raise ValueError("Dataset expansion changed source or quality policy")
    totals = {}
    for split in ("train", "val"):
        retained = {}
        with (previous / f"{split}.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                retained[row["shard"]] = row
        total = 0
        with (current / f"{split}.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                total += row["length"]
                existing = retained.pop(row["shard"], None)
                if existing is not None and existing != row:
                    raise ValueError("Dataset expansion changed existing filtered rows")
        if retained:
            raise ValueError("Dataset expansion removed or moved existing shards")
        totals[split] = total
    return totals


def build_policy(model_config, training_config):
    keys = (
        "action_dim",
        "horizon",
        "bins",
        "mot_width",
        "mot_layers",
        "mot_final_norm",
        "mot_heads",
        "state_dim",
        "action_expert",
        "use_state",
        "head_motion_conditioning",
        "head_motion_fps",
        "head_prediction",
        "phoenix",
        "joint58_rvq",
        "head_normalization",
    )
    return PaidexPolicy(
        build_backbone(model_config),
        **{k: model_config[k] for k in keys if k in model_config},
        loss_weights=training_config["loss_weights"],
        action_group_loss_weights=training_config.get("action_group_loss_weights"),
        compute_discrete_loss=training_config.get("compute_discrete_loss", True),
        compute_subtask_loss=training_config.get("compute_subtask_loss", True),
        flow_repeats=training_config.get('flow_repeats',1),
        flow_time_distribution=training_config.get('flow_time_distribution', 'legacy_beta'),
        flow_parallel_samples=training_config.get("flow_parallel_samples", 1),
        checkpoint_flow_repeats=training_config.get('checkpoint_flow_repeats',False),
    )


def build_optimizer(model, config):
    """Separate pretrained backbone and freshly initialized action parameters.

    Qwen-RobotManip discloses the grouping principle, but not numerical rates.
    Configuration values here are local choices, never claimed as paper values.
    Legacy configurations keep their original single-group optimizer.
    """
    fallback = config['learning_rate']
    if any(k in config for k in ('backbone_learning_rate','action_learning_rate','discrete_learning_rate')):
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        action_ids = {id(p) for p in model.action_head.parameters()}
        assert not backbone_ids.intersection(action_ids)
        projector_ids = {id(p) for p in model.phoenix_projector.parameters()} if model.phoenix_projector is not None else set()
        if getattr(model,'vlm_state_projector',None) is not None:
            projector_ids.update(id(p) for p in model.vlm_state_projector.parameters())
        if model.phoenix_config.get('fusion_type') == 'channel_concat_merger':
            projector_ids = {id(p) for p in model.backbone.model.visual.merger.parameters()}
        partitions = {'backbone': [], 'action': [], 'projector': [], 'discrete': []}
        for p in model.parameters():
            if p.requires_grad:
                name = ('projector' if id(p) in projector_ids else 'backbone' if id(p) in backbone_ids
                        else 'action' if id(p) in action_ids else 'discrete')
                partitions[name].append(p)
        groups = [dict(params=params, name=name, lr=config.get(f'{name}_learning_rate',fallback))
                  for name,params in partitions.items() if params]
        if any(group['lr']<=0 for group in groups):raise ValueError('Learning rates must be positive')
    else:
        groups = model.parameters()
    return torch.optim.AdamW(groups, lr=fallback, weight_decay=config['weight_decay'],
                             betas=tuple(config.get('adam_betas', (0.9, 0.999))))


def make_loader(dataset, collator, config, shuffle, epoch=0):
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    from .uniform_sampler import ChunkedRandomSampler
    pack_order = bool(getattr(dataset, 'packed_order', False))
    if shuffle and config.get('data_order') == 'packed_sequential' and not pack_order:
        raise ValueError('Packed sequential recipe requires the binary sampled manifest')
    if config["batch_size"] < 1:
        raise ValueError("Expected a positive local batch size")
    # Accelerate shards complete local batches exactly once; do not shard here.
    sampler = (ChunkedRandomSampler(dataset, generator,
               cache_dir=config.get('sampler_cache_dir'),
               selection_sha256=config.get('sampler_selection_sha256'))
               if shuffle and not pack_order else None)
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        sampler=sampler,
        shuffle=False,
        drop_last=bool(shuffle and config.get("train_drop_last",True)),
        generator=generator,
        num_workers=config["num_workers"],
        collate_fn=collator,
        pin_memory=config.get("pin_memory", False),
        # Validation uses the same static collator each time. Keep its workers
        # to avoid repeatedly forking the large dataset/model host process.
        persistent_workers=(not shuffle) and config.get('persistent_validation_workers',False) and config['num_workers']>0,
    )


@torch.no_grad()
def evaluate(model, loader, accelerator, max_batches, diagnostic_output=None):
    model.eval()
    sums = torch.zeros(8, device=accelerator.device)
    head_prediction = getattr(accelerator.unwrap_model(model),'head_prediction',False)
    from paidex_pretrain.models.head_prediction import HEAD_METRIC_NAMES
    head_sums = torch.zeros(len(HEAD_METRIC_NAMES)+5,device=accelerator.device) if head_prediction else None
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if accelerator.device.type == 'cuda' else None
        with torch.autocast(accelerator.device.type, dtype=torch.bfloat16, enabled=accelerator.device.type == "cuda" and accelerator.mixed_precision == "bf16"):
            result = model(**batch)
        bad = torch.stack([~torch.isfinite(result['losses'][k]) for k in ('discrete','action','subtask')]).any()
        any_bad = accelerator.reduce(bad.int(), reduction='sum')
        if any_bad.item():
            policy = accelerator.unwrap_model(model)
            enabled = [layer.compile_forward for layer in policy.action_head.layers]
            for layer in policy.action_head.layers: layer.compile_forward = False
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None: torch.cuda.set_rng_state(cuda_rng)
            with torch.autocast(accelerator.device.type, dtype=torch.bfloat16, enabled=accelerator.device.type == "cuda" and accelerator.mixed_precision == "bf16"):
                native = model(**batch)
            for layer,flag in zip(policy.action_head.layers,enabled): layer.compile_forward = flag
            diagnosis = dict(validation_batch=i,rank=accelerator.process_index,
                compiled_losses={k:float(v) for k,v in result['losses'].items()},
                native_mot_losses={k:float(v) for k,v in native['losses'].items()},
                compiled_velocity_finite=bool(torch.isfinite(result['velocity']).all()),
                native_velocity_finite=bool(torch.isfinite(native['velocity']).all()),
                state_max=float(batch['state'].abs().max()),action_max=float(batch['action'].abs().max()))
            if diagnostic_output:
                path=Path(diagnostic_output)
                (path/f'validation-failure-rank-{accelerator.process_index}.json').write_text(json.dumps(diagnosis,indent=2))
                torch.save({k:v.detach().cpu() if isinstance(v,torch.Tensor) else {a:b.detach().cpu() for a,b in v.items()} for k,v in batch.items()},path/f'validation-batch-rank-{accelerator.process_index}.pt')
            raise FloatingPointError(f'Validation nonfinite: {diagnosis}')
        counts = [
            batch["action_mask"].sum(),
            batch["action_mask"].sum(),
            batch["text_labels"][:, 1:].ne(-100).sum(),
        ]
        for j, name in enumerate(("discrete", "action", "subtask")):
            sums[j] += result["losses"][name].detach() * counts[j]
            sums[j + 3] += counts[j]
        sums[6] += result["action_mse_unweighted"].detach() * counts[1]
        sums[7] += counts[1]
        if head_prediction:
            group=result['action_group_mse_unweighted'];n=len(batch['action'])
            values=[group[k] for k in ('xyz','rotation','joint','head')]+[result['head_pose_metrics'][k] for k in HEAD_METRIC_NAMES]
            head_sums[:-1] += torch.stack(values)*n
            head_sums[-1] += n
    sums = accelerator.reduce(sums, reduction="sum")
    model.train()
    scores = {
        k: float(sums[i] / sums[i + 3].clamp_min(1))
        for i, k in enumerate(("discrete", "action", "subtask"))
    } | {"action_mse_unweighted": float(sums[6] / sums[7].clamp_min(1))}
    if head_prediction:
        hs=accelerator.reduce(head_sums,reduction='sum');means=(hs[:-1]/hs[-1].clamp_min(1)).cpu().tolist()
        scores['action_group_mse_unweighted']=dict(zip(('xyz','rotation','joint','head'),means[:4]))
        scores['head_pose_metrics']=dict(zip(HEAD_METRIC_NAMES,means[4:]))
        scores.update(head_flow_loss=means[3],hand_flow_loss=sum(means[:3])/3,
                      weighted_head_loss=.1*means[3],weighted_hand_loss=.9*sum(means[:3])/3,
                      head_pose_metric_mode='sampled_flow_x1_estimate')
    return scores


def run_validation(model, val_loader, accelerator, config, open_loop_validation, output,
                   subtask_validation=None, step=None):
    """A missing loss loader means no sampled-time forward/loss evaluation."""
    log = {}
    if val_loader is not None:
        log['validation'] = evaluate(model, val_loader, accelerator, config['eval_batches'],
                                     diagnostic_output=output)
        log['weighted_validation_losses'] = {
            name: config['loss_weights'][name] * log['validation'][name]
            for name in ('discrete', 'action', 'subtask')}
    if open_loop_validation is not None:
        log['validation_open_loop'] = open_loop_validation.evaluate(model)
        if getattr(open_loop_validation,'head_prediction',False):
            from .open_loop_validation import HEAD_FLOW_NAMES
            log['validation'] = {k:log['validation_open_loop'][k] for k in HEAD_FLOW_NAMES}
            log['validation']['windows']=log['validation_open_loop']['windows']
    subtask_config = config.get('subtask_validation', {})
    if (subtask_validation is not None and step is not None
            and step % subtask_config.get('every', config['eval_every']) == 0):
        log['validation_subtask'] = {'ce_unweighted': subtask_validation.evaluate(model)}
    return log


def train(args):
    from .startup_timing import StartupTiming
    startup = StartupTiming()
    startup.mark("trainer_main")
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    mc, dc, tc = map(
        read_config, (args.model_config, args.data_config, args.training_config)
    )
    from posttrain.runtime import resolve_training, deepspeed_settings
    resolve_training(tc, int(os.environ.get("WORLD_SIZE", "1")), require_steps=True, stage="pretrain")
    if tc.get("deepspeed_config") and not Path(tc["deepspeed_config"]).is_absolute():
        tc["deepspeed_config"] = str((Path(args.training_config).resolve().parent / tc["deepspeed_config"]).resolve())
    tc.setdefault("validation_loss_enabled", dc.get("storage_format") != "fused_left_camera_wuji_B_v1")
    tc.setdefault("subtask_dropout", 0.5)
    from mae_ab_runtime import validate_variant, make_schedules, verify_joint_training, validate_phoenix_config
    validate_variant(tc)
    validate_phoenix_config(mc, dc)
    if getattr(args, "initial_policy", None):
        raise ValueError("Fresh low-VLM trial refuses resume/initial-policy")
    if not mc.get("load_weights") or not mc.get("head_prediction"):
        raise ValueError("Requires official Qwen initialization and head prediction")
    dc["horizon"] = mc["horizon"]
    if bool(mc.get('head_prediction')) != bool(dc.get('head_motion_target')):
        raise ValueError('Model and data head prediction settings disagree')
    if bool(mc.get('head_motion_conditioning') or mc.get('head_prediction')) != bool((dc.get('head_motion_conditioning') or {}).get('enabled')):
        raise ValueError('Model and data head-motion settings disagree')
    if mc.get('head_prediction') and (tc.get('compute_subtask_loss') is not False or tc.get('subtask_dropout') != 0
                                    or tc['loss_weights'].get('subtask') != 0):
        raise ValueError('Head prediction run requires GT subtask, zero dropout and zero subtask loss')
    if mc.get("tiny"):
        dc["image_size"] = 32
    fsdp_config = dict(tc["fsdp"]) if tc.get("fsdp") else None
    if fsdp_config and isinstance(fsdp_config.get("mixed_precision_policy"), dict):
        dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
        fsdp_config["mixed_precision_policy"] = {
            key: dtypes[value] for key, value in fsdp_config["mixed_precision_policy"].items()
        }
    if fsdp_config and tc.get("deepspeed_config"):
        raise ValueError("FSDP and DeepSpeed cannot be enabled together")
    accelerator = Accelerator(
        fsdp_plugin=FullyShardedDataParallelPlugin(**fsdp_config) if fsdp_config else None,
        deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=deepspeed_settings(tc), zero3_init_flag=False)
        if tc.get("deepspeed_config") else None,
        # One schedule tick per global update, including FSDP data parallelism.
        step_scheduler_with_optimizer=not bool(tc.get("deepspeed_config") or fsdp_config),
        gradient_accumulation_plugin=accumulation_plugin(tc),
        mixed_precision=tc["mixed_precision"],
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
        if tc.get("subtask_dropout", 0.5) > 0
        else [],
    )
    if tc.get("cpu_affinity"):
        cores = tc["cpu_affinity"][accelerator.local_process_index]
        for task in Path("/proc/self/task").iterdir():
            os.sched_setaffinity(int(task.name), cores)
    set_seed(tc["seed"])
    output = Path(args.output)
    metrics_dir = Path(os.environ.get("PAIDEX_METRICS_DIR", str(output)))
    if os.environ.get("PAIDEX_REQUIRE_FRESH_RUN") == "1":
        from .launch_checks import check_fresh_run_collectively
        check_fresh_run_collectively(accelerator, metrics_dir,
                                     Path(os.environ["PAIDEX_CHECKPOINT_DIR"]))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    startup.mark("accelerator_ready")
    from .conv_warmup import warmup_fla_convolution
    warmup_fla_convolution(mc,tc,accelerator.device,output / f"conv-warmup-rank-{accelerator.process_index}.json")
    startup.mark("kernel_warmup_ready")
    manifest = Path(args.manifest_dir)
    dataset_class = (
        ImageActionDataset
        if dc.get("format") == "extracted_images"
        else EgoScaleDataset
    )
    collator_class = MultimodalCollator
    if mc.get('phoenix', {}).get('enabled'):
        from functools import partial
        from paidex_pretrain.phoenix_data import PhoenixJoint58Dataset, PhoenixJoint67Dataset, PhoenixVideo32Dataset, PhoenixCollator
        dataset_class = (PhoenixVideo32Dataset if dc.get('storage_format') == 'video32_joint67_h265_crf18_intra_v1'
                         else PhoenixJoint67Dataset if mc.get("head_prediction") else PhoenixJoint58Dataset)
        collator_class = partial(PhoenixCollator, phoenix_config=mc['phoenix'])
    assert not mc.get('phoenix', {}).get('enabled'), 'No-MAE ablation required'
    from paired_dataset import Video32Dataset
    if dc.get('published_release'):
        from newdata_release import Video32Dataset
    dataset_class = Video32Dataset
    dataset = dataset_class(
        manifest / "train.jsonl", manifest / "normalization.json", dc
    )
    if dc.get("train_indices"):
        from paidex_pretrain.data.indexed_dataset import IndexedDataset
        dataset = IndexedDataset(dataset, dc["train_indices"], dc.get("train_indices_count"))
    needs_validation = tc["validation_loss_enabled"] or tc.get("open_loop_validation", {}).get("enabled", False) or tc.get("subtask_validation", {}).get("enabled", False)
    valset = dataset_class(manifest / "val.jsonl", manifest / "normalization.json", dc) if needs_validation else None
    if dc.get('head_quantile_normalization',False):
        if mc.get('head_normalization') != dataset.normalizer.stats.get('head_motion'):
            raise ValueError('Model/dataset head normalization mismatch')
    elif mc.get('head_normalization') is not None:
        raise ValueError('Model head normalization enabled but dataset disabled')
    if not len(dataset):
        raise ValueError("Empty training manifest")
    dataset.shuffle_epoch = 0
    startup.mark("datasets_parsed")
    processor = build_processor(mc)
    collator = collator_class(
        processor,
        subtask_dropout=tc.get("subtask_dropout", 0.5),
        supervise_subtask=tc.get("loss_weights", {}).get("subtask", 1.0) > 0,
        max_text_tokens=dc.get("max_text_tokens"),
        seed=tc["seed"],
        augmentation={
            **dc.get("augmentation", {}),
            "camera_keys": dc.get("video_keys", []),
        },
    )
    val_collator = (collator_class(
        processor, supervise_subtask=tc.get("loss_weights", {}).get("subtask", 1.0) > 0, max_text_tokens=dc.get("max_text_tokens")
    ) if tc["validation_loss_enabled"] else None)
    open_loop_validation = None
    if tc.get("open_loop_validation", {}).get("enabled", False):
        from .open_loop_validation import OpenLoopValidation
        metric_collator = collator_class(processor, subtask_dropout=0.0,
                                             seed=42, supervise_subtask=False, max_text_tokens=dc.get("max_text_tokens"))
        open_loop_validation = OpenLoopValidation(valset, metric_collator, accelerator,
            manifest, metrics_dir, tc["open_loop_validation"])
    subtask_validation = None
    if tc.get('subtask_validation', {}).get('enabled', False):
        if open_loop_validation is None:
            raise ValueError('Subtask validation requires fixed open-loop validation windows')
        from .subtask_validation import SubtaskValidation
        subtask_collator = collator_class(
            processor, subtask_dropout=0.0, seed=42, supervise_subtask=True)
        subtask_validation = SubtaskValidation(
            valset, subtask_collator, accelerator,
            [identity['index'] for identity in open_loop_validation.identities],
            tc['subtask_validation'])
    if tc.get("deepspeed_config"):
        # Load the standalone DDP checkpoint before ZeRO partitions parameters.
        # Host RAM can hold this model; DeepSpeed shards it in prepare().
        from transformers.integrations.deepspeed import unset_hf_deepspeed_config
        unset_hf_deepspeed_config()
    # DeepSpeed BF16 casts the model and creates FP32 optimizer master weights
    # itself. Avoid a redundant whole-model BF16 -> FP32 -> BF16 round trip.
    ds_plugin = accelerator.state.deepspeed_plugin
    ds_bf16 = (
        ds_plugin is not None
        and ds_plugin.deepspeed_config.get("bf16", {}).get("enabled") is True
        and tc.get("mixed_precision") == "bf16"
    )
    initialize_model_fp32 = tc.get("fp32_optimizer_parameters", False) and not ds_bf16
    if getattr(args, "initial_policy", None):
        from accelerate import init_empty_weights
        with init_empty_weights():
            model = build_policy({**mc, "load_weights": False}, tc)
    else:
        model = build_policy(mc, tc)
        if initialize_model_fp32:
            model.float()
    startup.mark("model_initialized")
    qwen_checkpoint_layers = configure_qwen_checkpointing(model.backbone, tc)
    if accelerator.is_main_process and qwen_checkpoint_layers is not None:
        print(f"Qwen activation checkpoint layers: {qwen_checkpoint_layers}", flush=True)
    if getattr(args, "initial_policy", None):
        from safetensors.torch import load_file
        weights = load_file(args.initial_policy)
        incompatible = model.load_state_dict(weights, strict=False, assign=True)
        if incompatible.unexpected_keys or set(incompatible.missing_keys) - {"backbone.lm_head.weight"}:
            raise ValueError(f"Initial policy weights are incompatible: {incompatible}")
        model.backbone.tie_weights()
        if initialize_model_fp32:
            model.float()
        del weights
    if tc.get("zero3_leaf_policy", False):
        # ZeRO-3 must gather identically on ranks with/without LM supervision.
        # Gather the policy's parameters once rather than follow conditional heads.
        from deepspeed.utils import set_z3_leaf_modules
        set_z3_leaf_modules(model, [PaidexPolicy])
    if getattr(dataset, "action_dim", len(dataset.normalizer.low)) != mc["action_dim"]:
        raise ValueError("Action dimensions disagree with normalization")
    if dataset[0]["state"].numel() != mc.get("state_dim", mc["action_dim"]):
        raise ValueError("State dimensions disagree with model config")
    verify_joint_training(model)
    optimizer = build_optimizer(model, tc)
    from mae_ab_runtime import audit_optimizer
    audit_optimizer(model, optimizer)
    if [g.get("name") for g in optimizer.param_groups] != (["backbone", "action", "projector"] if (mc.get("phoenix",{}).get("enabled") or mc.get("joint58_rvq",{}).get("vlm_state_token")) else ["backbone", "action"]):
        raise RuntimeError("Expected trainable backbone, action and projector groups")
    lr_group_names = [group.get('name','all') for group in optimizer.param_groups]

    def schedule(step):
        if step < tc["warmup_steps"]:
            return (step + 1) / max(1, tc["warmup_steps"])
        progress = (step - tc["warmup_steps"]) / max(
            1, tc["max_steps"] - tc["warmup_steps"]
        )
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_schedules(optimizer.param_groups, tc, schedule))
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    startup.mark("optimizer_prepared")
    video32_verifier = None
    if tc.get("verification_only"):
        from video32_training_verifier import TrainingVerifier
        video32_verifier = TrainingVerifier(accelerator,model,tc)
    step, epoch, skip_batches = 0, 0, 0
    configuration = {
        "model": mc,
        "data": dc,
        "training": tc,
        "manifest_dir": str(manifest.resolve()),
    }
    if args.resume:
        checkpoint = Path(args.resume)
        previous = json.loads((checkpoint / "progress.json").read_text())
        old_configuration = previous["configuration"]
        if getattr(args, "allow_performance_change", False):
            import copy
            old_configuration = copy.deepcopy(old_configuration)
            compared_configuration = copy.deepcopy(configuration)
            for config in (old_configuration, compared_configuration):
                config["model"].pop("vision_attention_impl", None)
                config["model"].pop("causal_conv_impl", None)
                config["model"].pop("compile_backbone_norms", None)
                # Compare optimizer semantics, while allowing communication tuning.
                ds_path = config["training"].get("deepspeed_config")
                if ds_path:
                    ds = read_config(ds_path)
                    for key in ("wall_clock_breakdown", "steps_per_print"):
                        ds.pop(key, None)
                    zero = ds.get("zero_optimization", {})
                    for key in ("reduce_bucket_size", "allgather_bucket_size", "overlap_comm"):
                        zero.pop(key, None)
                    config["training"]["deepspeed_config"] = ds
                for key in ("validation_loss_enabled", "open_loop_validation", "gc_freeze_after_init", "gc_freeze_after_warmup_steps", "cpu_affinity", "compile_mot_layers", "fast_zero1_norm", "validate_fast_norm_steps", "num_workers", "pin_memory", "gradient_checkpointing", "qwen_checkpoint_text_layers", "qwen_checkpoint_vision_layers", "profile_steps", "profile_trace_steps", "gradient_diagnostics", "checkpoint_steps", "eval_steps", "checkpoint_every", "eval_every", "eval_batches"):
                    config["training"].pop(key, None)
        else:
            compared_configuration = configuration
        if getattr(args, "allow_dataset_expansion", False):
            if accelerator.is_main_process:
                totals = validate_dataset_expansion(old_configuration["manifest_dir"], compared_configuration["manifest_dir"])
                print(f"Validated dataset expansion: {totals}", flush=True)
            accelerator.wait_for_everyone()
            old_configuration["manifest_dir"] = compared_configuration["manifest_dir"]
        if getattr(args, "allow_training_subset", False):
            import copy
            from paidex_pretrain.data.idle import validate_training_subset
            old_configuration = copy.deepcopy(old_configuration)
            if accelerator.is_main_process:
                totals = validate_training_subset(old_configuration["manifest_dir"], compared_configuration["manifest_dir"])
                print(f"Validated active-only training subset: {totals}", flush=True)
            accelerator.wait_for_everyone()
            old_configuration["manifest_dir"] = compared_configuration["manifest_dir"]
        if getattr(args, "allow_batch_change", False):
            import copy
            old_configuration = copy.deepcopy(old_configuration)
            for key in ("batch_size", "gradient_accumulation", "gradient_checkpointing"):
                if key in tc:
                    old_configuration["training"][key] = tc[key]
        if old_configuration != compared_configuration:
            raise ValueError("Resume configuration differs from checkpoint")
        load_training_checkpoint(accelerator, checkpoint)
        step, epoch, skip_batches = (
            previous["step"],
            previous["epoch"],
            previous["batch_in_epoch"],
        )
        if getattr(args, "allow_batch_change", False):
            old_batch = previous["configuration"]["training"]["batch_size"]
            skip_batches = (skip_batches * old_batch + tc["batch_size"] - 1) // tc["batch_size"]
        if getattr(args, "allow_training_subset", False):
            # Old batch indices do not address the new selection. Begin a new
            # shuffle pass, preserving optimizer/scheduler step and all weights.
            epoch += 1
            skip_batches = 0
    from .optimizer_guard import guard_large_adamw_foreach
    base_optimizer = model.optimizer.optimizer if tc.get("deepspeed_config") else optimizer.optimizer
    optimizer_guards = guard_large_adamw_foreach(base_optimizer)
    if accelerator.is_main_process:
        (output / "optimizer_backend.json").write_text(json.dumps({
            "torch_version": torch.__version__, "guards": optimizer_guards,
            "groups": [{"name": g.get("name"), "foreach": g.get("foreach"),
                        "fused": g.get("fused"), "parameter_numel": [p.numel() for p in g["params"]]}
                       for g in base_optimizer.param_groups],
        }, indent=2))
        if optimizer_guards:
            print(json.dumps({"optimizer_safety_guards": optimizer_guards}), flush=True)
    if tc.get("fast_zero1_norm"):
        from .zero_norm import enable_fast_zero1_norm
        enable_fast_zero1_norm(model.optimizer, tc.get("validate_fast_norm_steps", 0))
    if tc.get("compile_mot_layers"):
        for layer in accelerator.unwrap_model(model).action_head.layers:
            layer.compile_forward = True
    if accelerator.is_main_process:
        (output / "training_precision.json").write_text(json.dumps({
            "mixed_precision": tc["mixed_precision"],
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "trainable_parameters": sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters() if p.requires_grad),
            "flow_repeats": tc.get('flow_repeats',1),
            "checkpoint_flow_repeats": tc.get('checkpoint_flow_repeats',False),
            "gradient_accumulation": tc['gradient_accumulation'],
            "effective_global_batch_size": tc['batch_size'] * tc['gradient_accumulation'] * accelerator.num_processes,
        }, indent=2))
        (output / "resolved_config.yaml").write_text(
            yaml.safe_dump(configuration, sort_keys=False)
        )
        (output / "normalization.json").write_text(
            (manifest / "normalization.json").read_text()
        )
    val_loader = (
        accelerator.prepare(make_loader(valset, val_collator, tc, False))
        if tc["validation_loss_enabled"] and len(valset)
        else None
    )
    optimizer.zero_grad()
    model.train()
    accumulation_metrics = AccumulationMetrics(tc["gradient_accumulation"])
    gradient_checks = []
    collect_gradient_checks = False
    warned_warmup_lengths = set()
    if tc.get("gradient_diagnostics", False):
        def diagnostic_hook(name):
            def hook(gradient):
                if collect_gradient_checks:
                    gradient_checks.append((name, torch.isfinite(gradient).all().detach()))
                return gradient
            return hook
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.register_hook(diagnostic_hook(name))
    import stage_profile
    if tc.get("profile_trace_steps"):
        stage_profile.install_transfer()
    if accelerator.is_main_process and tc.get("profile_trace_steps"):
        stage_profile.install(accelerator.unwrap_model(model), model)
    rank_timing = RankTiming(accelerator.process_index)
    update_timing = UpdateTiming()
    # Freeze initialized long-lived objects once per rank, outside step timing.
    # New objects still use automatic cyclic GC; do not repeat at each epoch.
    if tc.get("gc_freeze_after_init", False):
        gc_started = time.perf_counter()
        gc_collected = gc.collect()
        gc.freeze()
        print(json.dumps({"gc_freeze_after_init": {
            "rank": accelerator.process_index,
            "frozen_objects": gc.get_freeze_count(),
            "collected": gc_collected,
            "seconds": time.perf_counter() - gc_started,
            "automatic_gc_enabled": gc.isenabled(),
        }}), flush=True)
    gc_warmup_steps = int(tc.get("gc_freeze_after_warmup_steps", 0))
    gc_freeze_target = step + gc_warmup_steps if gc_warmup_steps > 0 else None
    while step < tc["max_steps"]:
        collator.epoch = epoch
        dataset.shuffle_epoch = epoch
        loader = accelerator.prepare(make_loader(dataset, collator, tc, True, epoch))
        if tc.get('paired_exact_one_epoch'):
            assert epoch == 0
            accumulation = tc['gradient_accumulation']
            assert len(loader) % accumulation == 0
            assert len(loader) // accumulation == tc['max_steps']
            assert tc['max_steps'] * tc['batch_size'] * accumulation * accelerator.num_processes == len(dataset)
            print(dict(event='paired_exact_epoch_verified',rank=accelerator.process_index,samples=len(dataset),local_microbatches=len(loader),updates=tc['max_steps']),flush=True)

        remaining = (
            accelerator.skip_first_batches(loader, skip_batches)
            if skip_batches
            else loader
        )
        previous_end = time.perf_counter()
        rank_timing.step = step + 1
        rank_timing.mark("data_wait_begin")
        for batch_index, batch in enumerate(remaining, start=skip_batches):
            rank_timing.step = step + 1
            rank_timing.batch_index = batch_index
            rank_timing.mark("batch_received")
            if step==0:startup.mark("first_batch_ready")
            if video32_verifier is not None: video32_verifier.batch(batch)
            collect_gradient_checks = tc.get("gradient_diagnostics", False) and step < 5
            warmup_settings = tc.get("fla_conv_warmup", {})
            token_length = batch["conditioned"]["input_ids"].shape[1]
            if warmup_settings.get("enabled") and token_length > warmup_settings["max_tokens"] and token_length not in warned_warmup_lengths:
                warned_warmup_lengths.add(token_length)
                print(json.dumps({"warmup_limit_exceeded": {"rank": accelerator.process_index, "step": step+1, "tokens": token_length, "max_tokens": warmup_settings["max_tokens"]}}), flush=True)
            gradient_checks.clear()
            profile = rank_timing.enabled or step < tc.get("profile_steps", 0) or (tc.get("timing_every", 0) > 0 and (step+1) % tc["timing_every"] == 0)
            if profile:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            data_seconds = start - previous_end
            if profile:
                update_timing.begin(previous_end)
            rank_timing.mark("forward_begin", tokens=int(token_length))
            trace = None
            if accelerator.is_main_process and step + 1 in tc.get("profile_trace_steps", []):
                trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False)
                stage_profile.active = True
                trace.start()
            ds_timings = {} if profile else None
            with accelerator.accumulate(model):
                with torch.autocast(accelerator.device.type, dtype=torch.bfloat16, enabled=accelerator.device.type == "cuda" and accelerator.mixed_precision == "bf16"):
                    result = model(**batch, measure_stages=profile)
                if profile:
                    torch.cuda.synchronize()
                forward_end = time.perf_counter()
                rank_timing.mark("forward_end")
                if not torch.isfinite(result["loss"]):
                    diagnostic = {"step": step + 1, "rank": accelerator.process_index,
                                  "losses": {k: float(v.detach()) for k, v in result["losses"].items()},
                                  "batch_tensors": {k: {"shape": list(v.shape), "finite": bool(torch.isfinite(v).all()),
                                      "min": float(v.min()), "max": float(v.max())} for k, v in batch.items() if torch.is_tensor(v) and v.numel()},
                                  "nonfinite_parameters": []}
                    for name, parameter in model.named_parameters():
                        if not torch.isfinite(parameter).all():
                            diagnostic["nonfinite_parameters"].append(name)
                            if len(diagnostic["nonfinite_parameters"]) >= 20:
                                break
                    (output / f"failure-rank-{accelerator.process_index}.json").write_text(json.dumps(diagnostic, indent=2))
                    torch.save(batch, output / f"failure-batch-rank-{accelerator.process_index}.pt")
                    raise FloatingPointError("Nonfinite training loss; diagnostic and batch saved")
                if tc.get("deepspeed_config") and model.zero_optimization_stage() <= 2:
                    # Check reduced gradients before the optimizer can corrupt weights.
                    overflow = deepspeed_backward_step(model, result["loss"],
                        accelerator.sync_gradients, tc.get("fast_zero1_norm", False), timings=ds_timings, stage_callback=rank_timing.mark if rank_timing.enabled else None)
                    if accelerator.sync_gradients:
                        if overflow:
                            failure = {"step": step + 1, "rank": accelerator.process_index,
                                       "reason": "nonfinite reduced gradients before optimizer update",
                                       "losses": {k: float(v.detach()) for k, v in result["losses"].items()}}
                            if gradient_checks:
                                flags = torch.stack([flag for _, flag in gradient_checks]).cpu().tolist()
                                failure["nonfinite_local_gradients_before_reduction"] = [name for (name, _), flag in zip(gradient_checks, flags) if not flag]
                            (output / f"failure-rank-{accelerator.process_index}.json").write_text(json.dumps(failure, indent=2))
                            torch.save(batch, output / f"failure-batch-rank-{accelerator.process_index}.pt")
                            raise FloatingPointError("Nonfinite gradients; optimizer update prevented")
                else:
                    rank_timing.mark("backward_begin")
                    accelerator.backward(result["loss"])
                    if rank_timing.enabled:
                        torch.cuda.synchronize()
                    rank_timing.mark("backward_end")
                if profile:
                    torch.cuda.synchronize()
                backward_end = time.perf_counter()
                if step==0:startup.mark("first_forward_backward_ready")
                if accelerator.sync_gradients:
                    if tc.get("deepspeed_config"):
                        norm = torch.as_tensor(model.get_global_grad_norm(), device=accelerator.device)
                    else:
                        norm = accelerator.clip_grad_norm_(
                            model.parameters(), tc["clip_grad_norm"]
                        )
                    if not torch.isfinite(norm):
                        raise FloatingPointError("Nonfinite gradient norm")
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            if profile:
                torch.cuda.synchronize()
            update_end = time.perf_counter()
            rank_timing.mark("update_end")
            if profile:
                update_timing.add(
                    [data_seconds, forward_end-start, ds_timings.get("backward", backward_end-forward_end),
                     ds_timings.get("optimizer_and_clip", 0.) + update_end-backward_end],
                    result, update_end, torch.cuda.max_memory_allocated()/2**30,
                    torch.cuda.max_memory_reserved()/2**30)
            if trace is not None:
                trace.stop()
                stage_profile.active = False
                stage_profile.summarize(trace, output / f"stage-profile-step-{step+1}.json")
                trace.export_chrome_trace(str(output / f"trace-step-{step+1}.json"))
                events = trace.key_averages(group_by_input_shape=True)
                (output / f"operators-step-{step+1}.txt").write_text(events.table(sort_by="self_cuda_time_total", row_limit=60))
            previous_end = update_end
            accumulation_metrics.add(result, batch)
            if not accelerator.sync_gradients:
                rank_timing.mark("data_wait_begin")
                continue
            step += 1
            metric_names = LOSS_NAMES
            rank_timing.mark("metrics_begin")
            update_metrics = accumulation_metrics.finish(accelerator)
            log = {
                "timestamp": time.time(),
                "step": step,
                "epoch": epoch,
                **update_metrics,
                "loss_reduction": "mean_across_microbatches_and_data_parallel_ranks",
                "lr": scheduler.get_last_lr()[0],
                "learning_rates": dict(zip(lr_group_names,scheduler.get_last_lr())),
                "gradient_norm": float(norm.detach()),
                "flow_repeats": tc.get('flow_repeats',1),
                "subtask_kept_in_last_microbatch": int(batch["subtask_keep"].sum()),
                "subtask_dropped_in_last_microbatch": int(
                    (~batch["subtask_keep"]).sum()
                ),
            }
            log["weighted_losses"] = {
                name: tc["loss_weights"][name] * log["losses"][name]
                for name in metric_names
            }
            if mc.get('head_prediction'):
                log['head_pose_metric_mode']='sampled_flow_x1_estimate'
            if profile:
                backward_seconds = ds_timings.get("backward", backward_end-forward_end)
                optimizer_seconds = ds_timings.get("optimizer_and_clip", 0.) + update_end-backward_end
                times = torch.tensor([data_seconds, forward_end-start, backward_seconds, optimizer_seconds, stage_profile.transfer_seconds()], device=accelerator.device)
                times = accelerator.gather(times[None]).max(0).values.cpu().tolist()
                log["timing_seconds_rank_max"] = dict(zip(("data_wait", "forward", "backward", "optimizer_and_clip", "data_transfer"), times))
                events = result.get("forward_stage_events", [])
                if len(events) == 5:
                    stage_times = torch.tensor([a.elapsed_time(b)/1000 for a,b in zip(events,events[1:])], device=accelerator.device)
                    stage_times = accelerator.gather(stage_times[None]).max(0).values.cpu().tolist()
                    log["forward_seconds_rank_max"] = dict(zip(("qwen", "subtask_head", "discrete_head", "mot"), stage_times))
                log["peak_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
                # Includes every microbatch in this optimizer update, on every rank.
                log.update(update_timing.finish(accelerator))
            rank_timing.mark("metrics_end")
            if (val_loader is not None or open_loop_validation is not None) and (step % tc["eval_every"] == 0 or step in tc.get("eval_steps", [])):
                rank_timing.mark("validation_begin")
                log.update(run_validation(model, val_loader, accelerator, tc,
                                          open_loop_validation, output, subtask_validation, step))
                rank_timing.mark("validation_end")
            if accelerator.is_main_process:
                rank_timing.mark("metrics_file_begin")
                with (metrics_dir / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(log) + "\n")
                rank_timing.mark("metrics_file_end")
                rank_timing.mark("stdout_begin")
                print(json.dumps(log), flush=True)
                rank_timing.mark("stdout_end")
            if tc.get("save_checkpoints", True) and (step % tc["checkpoint_every"] == 0 or (tc.get("additional_checkpoint_every") and step % tc["additional_checkpoint_every"] == 0) or step == tc["max_steps"] or step in tc.get("checkpoint_steps", [])):
                rank_timing.mark("checkpoint_begin")
                checkpoint = Path(os.environ["PAIDEX_CHECKPOINT_DIR"]) / f"checkpoint-{step:07d}"
                save_training_checkpoint(accelerator,checkpoint,{
                    "step":step,"epoch":epoch,"batch_in_epoch":batch_index+1,
                    "configuration":configuration,
                },manifest/'normalization.json')
                rank_timing.mark("checkpoint_end")
            if step == gc_freeze_target:
                accelerator.wait_for_everyone()
                torch.cuda.synchronize()
                rank_timing.mark("postwarm_gc_begin")
                gc_started = time.perf_counter()
                gc_collected = gc.collect()
                gc.freeze()
                print(json.dumps({"gc_freeze_after_warmup": {"rank": accelerator.process_index, "step": step, "frozen_objects": gc.get_freeze_count(), "collected": gc_collected, "seconds": time.perf_counter() - gc_started}}), flush=True)
                rank_timing.mark("postwarm_gc_end")
                accelerator.wait_for_everyone()
            rank_timing.mark("step_end")
            rank_timing.step = step + 1
            rank_timing.mark("data_wait_begin")
            previous_end = time.perf_counter()
            if step >= tc["max_steps"]:
                break
        epoch += 1
        skip_batches = 0
    if video32_verifier is not None:
        video32_verifier.finish(Path(os.environ["PAIDEX_CHECKPOINT_DIR"])/f"checkpoint-{step:07d}")
    rank_timing.close()
    accelerator.wait_for_everyone()


from torch.distributed.elastic.multiprocessing.errors import record

@record
def main():
    parser = argparse.ArgumentParser()
    for name in (
        "model-config",
        "data-config",
        "training-config",
        "manifest-dir",
        "output",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--resume")
    parser.add_argument("--allow-batch-change", action="store_true")
    parser.add_argument("--allow-performance-change", action="store_true")
    parser.add_argument("--allow-dataset-expansion", action="store_true")
    parser.add_argument("--allow-training-subset", action="store_true")
    parser.add_argument("--initial-policy")
    train(parser.parse_args())


if __name__ == "__main__":
    main()

