"""Predict both instructions for each observation with matched random seeds."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from posttrain.adapters.pretrain.bridge import load
from posttrain.config import load_config
from posttrain.flow import integrate, move

from .dataset import MANIFEST_SHA256, Dataset, decode_absolute


def paired_noise(pair, device):
    # Independent streams for hand and head motion. Each A/B pair shares both.
    def sample(seed, width):
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(
            32, width, generator=gen, device=device, dtype=torch.bfloat16
        )

    key = pair["observation_id"]
    noise = []
    for i, seed in enumerate(pair["paired_seed_ids"]):
        hseed = int(sha256(f"{key}:head:{i}".encode()).hexdigest()[:8], 16)
        noise.append(torch.cat((sample(seed, 58), sample(hseed, 9)), dim=-1))
    return torch.stack(noise).repeat_interleave(2, dim=0)


def predict(bundle, cfg, data, pair):
    model, collator, state_norm, action_norm, _ = bundle
    i = pair["input_index"]
    state, anchor = data.states[i], data.anchors[i]
    device = next(model.parameters()).device
    side = cfg["data"]["image_size"]
    with Image.open(data.root / pair["image"]) as im:
        image = im.convert("RGB").resize((side, side), Image.Resampling.BICUBIC)
    fields = [
        {"images": [image], "instruction": c["instruction"], "subtask": c["subtask"]}
        for c in pair["conditions"]
    ]
    seeds = pair["paired_seed_ids"]
    options = cfg["inference"]
    rvq = options["head"] == "rvq"
    inputs = move(
        dict(collator.encode(fields * len(seeds) if rvq else fields, "conditioned")),
        device,
    )
    if torch.equal(*inputs["input_ids"][:2]):
        raise ValueError("The two prompts must have distinct encodings")
    normalized = torch.from_numpy(state_norm.encode(state)).to(device)
    inputs = model.add_vlm_state(
        inputs, normalized[None].repeat(len(inputs["input_ids"]), 1)
    )
    if rvq:
        anchors = torch.as_tensor(anchor, device=device, dtype=torch.float32)[
            None
        ].repeat(8, 1, 1, 1)
        xyz, _ = model.predict_rvq(
            inputs, anchors, seeds=[s for s in seeds for _ in range(2)]
        )
        return xyz.float().cpu().numpy().reshape(4, 2, 32, 2, 21, 3)
    _, memory = model.encode_prefix(inputs)
    memory = [m.repeat(4, *([1] * (m.ndim - 1))) for m in memory]
    prefix = model.action_prefix_mask(inputs).repeat(4, 1)
    states = normalized[None].repeat(8, 1)
    noise = paired_noise(pair, device)
    mask = torch.ones_like(noise, dtype=torch.bool)

    def velocity(x, t):
        return model.action_head(x, states, t, memory, prefix, mask)

    actions = integrate(noise, mask, options["flow_steps"], velocity)
    hands = actions[..., :58].float().cpu().numpy().reshape(4, 2, 32, 58)
    return decode_absolute(anchor, action_norm.decode_absolute(hands, state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--head", choices=["flow", "rvq"])
    parser.add_argument(
        "--limit", type=int, help="Smoke test only. Partial runs cannot be scored."
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["stage"] != "pretrain":
        parser.error("Select a Paidex pre-training config")
    if args.head:
        cfg["inference"]["head"] = args.head
    data = Dataset(args.data)
    if args.limit is not None and not 1 <= args.limit <= len(data.pairs):
        parser.error("Invalid observation count")
    pairs = data.pairs
    if args.limit is not None:
        # Alternate factors so a short smoke test covers both tasks.
        hand = [p for p in pairs if p["factor"] == "hand"]
        target = [p for p in pairs if p["factor"] == "target"]
        pairs = [p for group in zip(hand, target, strict=True) for p in group][
            : args.limit
        ]
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {
        "dataset_sha256": MANIFEST_SHA256,
        "size": cfg["size"],
        "head": cfg["inference"]["head"],
        "flow_steps": cfg["inference"]["flow_steps"],
        "observations": len(pairs),
    }
    (args.output / "run.json").write_text(json.dumps(settings, indent=2))
    bundle = load(cfg, "cuda")
    bundle[0].float()
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i, pair in enumerate(pairs, 1):
            xyz = predict(bundle, cfg, data, pair)
            key = pair["observation_id"]
            np.savez(
                args.output / f"{key}.npz",
                observation_id=key,
                condition_ids=[c["condition_id"] for c in pair["conditions"]],
                seeds=pair["paired_seed_ids"],
                points_camera=xyz,
            )
            if i == 1 or i % 25 == 0 or i == settings["observations"]:
                print(f"Predicted {i}/{settings['observations']} pairs", flush=True)


if __name__ == "__main__":
    main()
