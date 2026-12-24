from pathlib import Path
from itertools import islice
import os
import runpy


def prepare(cfg):
    os.environ["HANDSON_DATA"] = cfg["data"]["data_root"]
    runpy.run_module(__package__ + ".prepare", run_name="__main__")


class RankBatches:
    def __init__(self, sampler, rank, batch, world):
        self.sampler, self.rank, self.batch, self.world = sampler, rank, batch, world

    def __len__(self):
        return len(self.sampler) // (self.batch * self.world)

    def __iter__(self):
        it = iter(self.sampler)
        start = self.rank * self.batch
        for _ in range(len(self)):
            block = list(islice(it, self.batch * self.world))
            yield block[start:start + self.batch]


def batches(cfg, rank):
    from .handson_ae.grouped_windows import GroupedFrames, ShuffledEpisodeGroups
    from .handson_ae.vision import HandsOnCollator
    from posttrain.data.processor import build_processor
    d, t, m = cfg["data"], cfg["training"], cfg["model"]
    folder = Path(cfg["manifest_dir"])
    ds = GroupedFrames(camera_config=d, manifest=folder/"train.jsonl", normalization=folder/"normalization.json",
                       action_dim=d["action_dim"], representation=d["representation"])
    stream = ShuffledEpisodeGroups([r["frames"] for r in ds.rows], t["sampler_seed"], 0,
                                   t["max_steps"] * t["expected_global_batch_size"], t["windows_per_group"])
    sampler = RankBatches(stream, rank, t["batch_size"], t["expected_world_size"])
    return dict(dataset=ds, batch_sampler=sampler,
                collate_fn=HandsOnCollator(build_processor(m), m["phoenix"])), None


def build(cfg, device):
    from .handson_ae.model import load_pretrained
    from posttrain.training.activation_checkpointing import configure_qwen_checkpointing
    net, report = load_pretrained(cfg)
    t = cfg["training"]
    configure_qwen_checkpointing(net.backbone, t)
    net.action_head.checkpoint_layers = t["checkpoint_action_layers"]
    return net.to(device)


def inputs(batch):
    names = ("prefix", "conditioned", "text", "text_labels", "action", "action_mask",
             "state", "subtask_keep", "subtask_available")
    return {k: batch[k] for k in names}


def load(cfg, device):
    from .handson_ae.policy import Policy
    return Policy(cfg["inference"]["checkpoint"], cfg, device)


def plan(net, cfg, obs, index, seed):
    ic = cfg["inference"]
    return net(obs["state"], obs["images"], obs["instruction"], steps=ic["flow_steps"]), ic["replan"], None
