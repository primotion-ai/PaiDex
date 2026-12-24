import os
from pathlib import Path


def prepare(cfg):
    os.environ["BENCH2DEX_DATA"] = cfg["data"]["data_root"]
    from .base.src.prepare import prepare
    prepare()


def batches(cfg, rank):
    os.environ["BENCH2DEX_DATA"] = cfg["data"]["data_root"]
    from .robot_norm import RobotData, RobotCollator
    from .four_sampler import RankBatches
    ds = RobotData()
    tc = cfg["training"]
    sampler = RankBatches(ds, 0, tc["max_steps"], rank, 1,
                          tc["expected_world_size"], tc["batch_size"])
    return dict(dataset=ds, batch_sampler=sampler, collate_fn=RobotCollator()), None


def build(cfg, device):
    from .wrist_init import spec, build_four
    from .repeat_flow import RepeatedFlow
    tc = cfg["training"]
    net = build_four(None, dict(wrist_init=spec(), initial=cfg["initial_checkpoint"]), device)
    net.base._audit_state_tokens = True
    return RepeatedFlow(net, repeats=tc["flow_repeats"], parallel=tc["flow_parallel_samples"],
                        expert_gc=tc["expert_gc"], llm_gc=tc["llm_checkpointing"])


def inputs(batch):
    return batch


def weights(net):
    return net.policy


def load(cfg, device):
    from .geometry.query import Paidex
    return Paidex(Path(cfg["inference"]["checkpoint"]), device=device)


def plan(net, cfg, obs, index, seed):
    from .geometry.codec import TASKS
    task = str(obs["task_id"]).split("_")[0].zfill(2)
    if obs.get("robot", TASKS[task]["robot"]) != TASKS[task]["robot"]:
        raise ValueError("Wrong robot for task")
    images = [obs["images"][k] for k in cfg["data"]["views"]]
    ic = cfg["inference"]
    n = ic["replan"]
    if n == "task_schedule":
        schedule = ic["task_schedule"][task]
        n = schedule[min(index, len(schedule)-1)]
    y = net.predict(task, images, obs["instruction"], obs["state"], names=obs.get("names"),
                    seed=seed, steps=ic["flow_steps"])
    return y, n, None
