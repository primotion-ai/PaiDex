"""One training launcher. Call once per machine, from the repository root."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from .config import load_config, adapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, metavar="N",
                   help="Number of optimizer updates. Overrides PAIDEX_MAX_STEPS.")
    mode = p.add_mutually_exclusive_group()
    for arg in ("dry-run", "prepare", "probe"):
        mode.add_argument("--" + arg, action="store_true")
    args = p.parse_args()
    if args.max_steps is not None:
        if args.max_steps < 1:
            p.error("--max-steps must be a positive integer")
        os.environ["PAIDEX_MAX_STEPS"] = str(args.max_steps)
    training = not (args.prepare or args.dry_run or args.probe)
    try:
        cfg = load_config(args.config, require_steps=training or
                          (args.dry_run and "PAIDEX_MAX_STEPS" in os.environ))
    except ValueError as exc:
        p.error(str(exc))
    stage = cfg["stage"]
    nodes, gpus = cfg["nodes"], cfg["gpus_per_node"]
    rank = int(os.getenv("NODE_RANK", 0))
    if not 0 <= rank < nodes:
        p.error("NODE_RANK is outside the configured topology")
    if nodes > 1 and not (args.dry_run or args.prepare) and not (os.getenv("MASTER_ADDR") and "NODE_RANK" in os.environ):
        p.error("Set MASTER_ADDR and NODE_RANK for multi-node training")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}", f"--nproc-per-node={gpus}"]
    if nodes == 1:
        cmd += ["--standalone"]
    else:
        cmd += [f"--node-rank={rank}", "--master-addr=" + os.getenv("MASTER_ADDR", "localhost"),
                "--master-port=" + os.getenv("MASTER_PORT", "29500")]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
               OMP_NUM_THREADS="6" if stage == "pretrain" else "2", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PAIDEX_WANDB_SYNC="0")
    paths = [str(Path.cwd())]
    prepare = None
    if stage == "posttrain":
        if args.prepare:
            return adapter(cfg).prepare(cfg)
        cmd += ["-m", "posttrain.train", "--config", args.config]
        if args.probe:
            cmd.append("--probe")
    elif stage == "rvq":
        paths.append(str(Path("pretrain/rvq").resolve()))
        env["CODEC_CONFIG"] = cfg["recipe"]
        prepare = [sys.executable, "-m", "codebook.prepare"]
        cmd += ["-m", "codebook.train", "--batch", str(cfg["batch_size"]), "--steps", str(cfg["max_steps"]),
                "--checkpoint-every", str(cfg["checkpoint_every"]), "--warmup", str(cfg["warmup_steps"])]
        if args.probe:
            cmd.append("--preflight")
    else:
        if args.probe:
            p.error("Use --dry-run to inspect the multi-node pretraining command")
        paths.extend(str(Path("pretrain", n).resolve()) for n in ("src", "runtime", "rvq"))
        folder = Path("pretrain", cfg["size"], "config")
        out = Path(os.getenv("PAIDEX_OUTPUT", cfg["output"]))
        metrics = out/f"node-{rank}"/"metrics"
        env.update(ACCELERATE_USE_FSDP="false", ACCELERATE_USE_DEEPSPEED="true",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PAIDEX_REQUIRE_FRESH_RUN="1",
                   PAIDEX_CHECKPOINT_DIR=str(out/"checkpoints"), PAIDEX_METRICS_DIR=str(metrics))
        prepare = [sys.executable, "pretrain/prepare.py", str(folder), str(out/"manifests")]
        cmd += ["-m", "paidex_pretrain.training.train"]
        for name in ("model", "training", "data"):
            cmd += ["--"+name+"-config", str(folder/(name+".yaml"))]
        cmd += ["--manifest-dir", str(out/"manifests"), "--output", str(metrics)]
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    if args.dry_run:
        prefix = []
        if stage == "posttrain":
            prefix = [f"PAIDEX_MAX_STEPS={cfg['training']['max_steps']}"]
        elif "PAIDEX_MAX_STEPS" in env:
            prefix = ["PAIDEX_MAX_STEPS=" + env["PAIDEX_MAX_STEPS"]]
        print(shlex.join(prefix + cmd))
        return
    if args.prepare or stage == "pretrain":
        subprocess.run(prepare, env=env, check=True)
        if args.prepare:
            return
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
