import os
from pathlib import Path
import subprocess
import sys


def paths(cfg):
    cache = Path(cfg["data"]["cache"]).resolve()
    os.environ.update(PAIDEX_CACHE=str(cache), DATA=str(Path(cfg["data"]["data_root"]).resolve()),
                      RGB=str(cache/"rgb"))
    return cache


def prepare(cfg):
    cache = paths(cfg)
    cache.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path.cwd()), os.getenv("PYTHONPATH", "")]))
    for module in ("dex", "cache", "wrists", "batches"):
        subprocess.run([sys.executable, "-m", __package__ + "." + module], cwd=cache, env=env, check=True)


def batches(cfg, rank):
    paths(cfg)
    from .batches import Batches
    from .policy import collator
    tc = cfg["training"]
    layout = dict(world=tc["expected_world_size"], batch=tc["batch_size"], steps=tc["max_steps"])
    ds, val = Batches(rank, **layout), Batches(rank, False, **layout)
    ds.coll = val.coll = collator()
    return dict(dataset=ds, batch_size=None, sampler=range(cfg["training"]["max_steps"])), val


def smoke_batches(ds, count):
    """Use the same state, target, view and processor paths on one training episode."""
    from .batches import views
    row = ds.groups[0][0][0]
    return [ds.collate_examples([0], [ds.sample(row, i)],
                                [dict(images=views(row, i), instruction=row["text"])])
            for i in range(count)]


def build(cfg, device):
    from .policy import model
    return model(initial=cfg["initial_checkpoint"], device=device)


def inputs(batch):
    import torch
    p, s, a, mask, groups = batch
    return dict(hand_counts=torch.bincount(groups % 7, minlength=7).tolist(), prefix=None,
                text=None, text_labels=None, conditioned=p, state=s, action=a, action_mask=mask)


def after_backward(net, args):
    import torch
    from torch import distributed as dist
    from .native import skip_absent
    counts = torch.tensor(args["hand_counts"], device=args["state"].device)
    dist.all_reduce(counts)
    skip_absent(net, counts.tolist())


def load(cfg, device):
    from .policy import model, collator
    return model(Path(cfg["inference"]["checkpoint"]), device=device).eval(), collator()


def plan(net, cfg, obs, index, seed):
    from .execution import Execution
    ic = cfg["inference"]
    decoder = Execution(obs["hand"], obs["task_id"], obs["contract"],
                        replan=ic["replan"], steps=ic["flow_steps"])
    y = decoder.plan(*net, obs["images"], obs["state"])
    return y, ic["replan"], decoder.command
