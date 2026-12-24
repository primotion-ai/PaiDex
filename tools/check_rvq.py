"""One GPU, three RVQ updates using 96 packed Video32 samples. Writes no weights."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import yaml
from check_pretrain import ROOT, Video32Dataset
from codebook.normalization import encode, load_stats
from codebook.representation import transform
from codebook.split_model import SplitTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if Path.cwd() != ROOT or not torch.cuda.is_available():
        parser.error("Run from the repository root on a CUDA host")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT / "configs/rvq.yaml").read_text())
    folder = ROOT / "pretrain/4b/config"
    dc = yaml.safe_load((folder / "data.yaml").read_text())
    dc["video32_aligned_stream_overlay"] = None
    manifest = args.manifest or Path(dc["data_root"]) / "manifests/train.jsonl"
    ds = Video32Dataset(manifest, folder / "normalization.json", dc)
    ds.shuffle_epoch = 0
    # The diagnostic consumes three complete packs independently of training.
    width = 32
    from posttrain.runtime import resolve_training
    resolve_training(cfg, 1, stage="rvq")
    if len(ds) < 3 * width:
        parser.error(f"Expected at least {3 * width} rows")
    root = ROOT / "pretrain/rvq"
    model = SplitTokenizer(json.loads((root / "architecture.json").read_text())).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01, fused=True)
    stats = load_stats(str(root / "normalization/normalization.json"))
    norm = {k: torch.as_tensor(v, device="cuda") for k, v in stats.items()}
    for step in range(1, 4):
        rows = [ds[(step - 1) * width + i] for i in range(width)]
        action, state, valid = [torch.stack([r[key] for r in rows]).cuda()
                                for key in ("rvq_absolute", "rvq_anchor", "rvq_hand_mask")]
        mask = valid.repeat_interleave(29, -1)
        x = encode(transform(action, state, "relative_wrist_t0"), norm, "action").masked_fill(~mask, 0)
        anchor = encode(state, norm, "state")
        lr = 1e-4 * min(step / max(1, cfg["warmup_steps"]), 1.) * (.1 + .45 * (1 + math.cos(math.pi * step / cfg["max_steps"])))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, ids, mse, commit = model(x, anchor, mask)
            loss = mse + .25 * commit
        if not torch.isfinite(loss) or ids.shape != (width, 8, 16) or not (0 <= ids.min() and ids.max() < 2048):
            raise ValueError("Invalid RVQ loss or indices")
        loss.backward()
        norms = [torch.nn.utils.clip_grad_norm_(p.parameters(), 1., error_if_nonfinite=True).item()
                 for p in model.parts]
        if min(norms) <= 0:
            raise RuntimeError("Missing RVQ gradient")
        tracked = next(p for p in model.parameters() if p.grad is not None and p.grad.norm().item() > 0)
        old = tracked.detach().clone()
        opt.step()
        delta = (tracked.detach() - old).abs().max().item()
        if not 0 < delta < float("inf"):
            raise RuntimeError("No finite parameter update")
        print(json.dumps(dict(loss=loss.item(), grad_norms=norms, delta=delta, lr=lr)), flush=True)
    with torch.no_grad():
        decoded = model.eval().decode(ids, anchor)
        if decoded.shape != action.shape or not torch.isfinite(decoded).all():
            raise ValueError("Invalid reconstructed actions")
        print("decoded", decoded.shape)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as metrics:
        os.environ["PAIDEX_METRICS_DIR"] = metrics
        main()
