"""The base policy accepts observed absolute Joint58 in camera coordinates."""
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image
import torch
import yaml
from posttrain.flow import move


def load(cfg, device):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    root = Path(__file__).resolve().parents[3]/"pretrain"
    for child in ("src", "runtime", "rvq"):
        sys.path.insert(0, str(root/child))
    from paidex_pretrain.training.train import build_policy
    from paidex_pretrain.data.processor import build_processor
    from paidex_pretrain.data.collate import MultimodalCollator
    from paidex_pretrain.data.wrist_stepwise import StepwiseWristNormalizer
    from paidex_pretrain.data.head_normalization import HeadNormalizer
    folder = root/cfg["size"]/"config"
    m, t = [yaml.safe_load((folder/(k+".yaml")).read_text()) for k in ("model", "training")]
    with init_empty_weights():
        net = build_policy(dict(m, load_weights=False), t)
    weights = Path(cfg["inference"]["checkpoint"])/"model.safetensors"
    net.load_state_dict(load_file(str(weights)), strict=True, assign=True)
    net.backbone.tie_weights()
    net.to(device).eval()
    coll = MultimodalCollator(build_processor(m), supervise_subtask=False, max_text_tokens=1024)
    stats = json.loads((folder/"normalization.json").read_text())
    return (net, coll, StepwiseWristNormalizer(stats, "state"),
            StepwiseWristNormalizer(stats, "action"), HeadNormalizer(stats["head_motion"]))


def plan(bundle, cfg, obs, index, seed):
    net, coll, state_norm, action_norm, head_norm = bundle
    anchor = np.asarray(obs["state"], dtype=np.float32)
    if anchor.shape != (58,):
        raise ValueError("Expected absolute Joint58")
    state = torch.from_numpy(state_norm.encode(anchor))
    rgb = Image.fromarray(obs["images"]["front"]).convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
    sample = dict(images=[rgb], instruction=obs["instruction"], subtask=obs.get("subtask", ""), state=state)
    device = next(net.parameters()).device
    inputs = move(dict(coll.encode([sample], "conditioned")), device)
    ic = cfg["inference"]
    with torch.autocast(device.type, dtype=torch.bfloat16):
        if ic["head"] == "rvq":
            values, _ = net.joint58_rvq.predict(net, inputs, torch.from_numpy(anchor[None]).to(device), seeds=[seed])
            return values[0].float().cpu().numpy(), ic["replan"], None
        y = net.predict_actions(inputs, state[None].to(device), steps=ic["flow_steps"])[0].float().cpu().numpy()
    hands = action_norm.decode_absolute(y[:, :58], anchor)
    return np.concatenate([hands, head_norm.decode(y[:, 58:])], -1), ic["replan"], None
