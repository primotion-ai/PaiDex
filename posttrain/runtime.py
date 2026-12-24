"""Resolve training budgets from the local launch environment."""
import json
import os
from pathlib import Path


def option(key, default=None, *, minimum=1):
    key = "PAIDEX_" + key
    raw = os.getenv(key, default)
    if raw is None:
        raise ValueError(f"Set {key} before launching training")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer") from None
    if value < minimum:
        raise ValueError(f"{key} must be at least {minimum}")
    return value


def topology():
    return option("NODES", 1), option("GPUS_PER_NODE", 1)


def resolve_training(tc, world, *, require_steps=False, stage="posttrain"):
    """Training-only values. Inference and preflight need no launch settings."""
    if world < 1:
        raise ValueError("Empty process group")
    # Only diagnostics and configuration inspection may use a short schedule.
    default_steps = tc.get("max_steps") if stage == "posttrain" else None
    if default_steps is None and not require_steps:
        default_steps = 3
    if default_steps is None and not os.getenv("PAIDEX_MAX_STEPS"):
        raise ValueError("Specify --max-steps N or set PAIDEX_MAX_STEPS before training")
    steps = option("MAX_STEPS", default_steps)
    batch = option("BATCH_SIZE", 1)
    warmup = option("WARMUP_STEPS", min(steps - 1, max(1, steps // 20)), minimum=0)
    if warmup >= steps:
        raise ValueError("Warmup must end before the last update")
    tc.update(max_steps=steps, batch_size=batch, warmup_steps=warmup,
              checkpoint_every=option("SAVE_EVERY", steps),
              expected_world_size=world, expected_global_batch_size=world * batch)
    if stage == "pretrain":
        tc.update(eval_every=option("EVAL_EVERY", steps),
                  additional_checkpoint_every=option("EXTRA_SAVE_EVERY", 0, minimum=0))
    elif stage == "posttrain":
        tc["eval_every"] = option("EVAL_EVERY", 0, minimum=0)
    if "fla_conv_warmup" in tc:
        tc["fla_conv_warmup"]["world_size"] = world
    return tc


def deepspeed_settings(tc):
    settings = json.loads(Path(tc["deepspeed_config"]).read_text())
    micro, accum = tc["batch_size"], tc["gradient_accumulation"]
    settings.update(train_micro_batch_size_per_gpu=micro, gradient_accumulation_steps=accum,
                    train_batch_size=micro * accum * tc["expected_world_size"])
    return settings
