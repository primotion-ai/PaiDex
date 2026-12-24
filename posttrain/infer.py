"""Single observation to replannable native commands, with no simulator side effects."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .config import load_config, adapter


@dataclass
class Plan:
    values: np.ndarray
    length: int
    decode: object = None

    def command(self, i, current=None):
        if not 0 <= i < self.length:
            raise IndexError("Replan before requesting the next command")
        if self.decode is None:
            return self.values[i].copy()
        if current is None or np.shape(current) != (2, 31) or not np.isfinite(current).all():
            raise ValueError("Expected current native state with shape (2,31)")
        return self.decode(self.values, i, np.asarray(current))


class Policy:
    def __init__(self, config, device="cuda", checkpoint=None):
        self.cfg = load_config(config)
        if checkpoint:
            self.cfg["inference"]["checkpoint"] = str(checkpoint)
        self.api = adapter(self.cfg)
        self.net = self.api.load(self.cfg, device)

    def predict(self, obs, *, episode_seed=42, query_index=0):
        import torch
        if query_index < 0 or not np.isfinite(obs["state"]).all():
            raise ValueError("Invalid query or state")
        seed = (int(episode_seed) * 1000003 + query_index) % (2**63 - 1)
        with torch.inference_mode(), torch.random.fork_rng():
            torch.manual_seed(seed)
            values, n, decoder = self.api.plan(self.net, self.cfg, obs, query_index, seed)
        if len(values) != 32 or not 1 <= n <= len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid planned trajectory")
        return Plan(values, n, decoder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint")
    p.add_argument("--check", action="store_true", help="Load parameters without running an observation")
    p.add_argument("--input", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--output", type=Path, default=Path("command.npy"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--query-index", type=int, default=0)
    args = p.parse_args()
    if not args.check and not (args.input and args.metadata):
        p.error("Provide --input and --metadata or --check")
    policy = Policy(args.config, args.device, args.checkpoint)
    if args.check:
        print(policy.cfg.get("benchmark", policy.cfg.get("size")), "weights loaded")
        return
    obs = json.loads(args.metadata.read_text())
    with np.load(args.input, allow_pickle=False) as f:
        obs["state"] = f["state"]
        obs["images"] = {k: f[k] for k in policy.cfg["data"]["views"] if k in f}
    plan = policy.predict(obs, episode_seed=args.seed, query_index=args.query_index)
    np.save(args.output, plan.command(0, obs["state"]), allow_pickle=False)
    print("Commands before replanning:", plan.length)


if __name__ == "__main__":
    main()
