# Paidex Pre-Training

[Paidex](../README.md) · [Checkpoints](README.md#load-checkpoint) · [Training](README.md#training) · [Inference](README.md#inference) · [RVQ](README.md#rvq)

Pre-train Paidex at three model sizes or train the RVQ action tokenizer separately.

## Load Checkpoint

Download the [checkpoints](../README.md#checkpoints) and place the Qwen3.5 configuration, tokenizer, image processor, and chat template in the matching directory.

| Model | Config | Qwen3.5 |
|---|---|---|
| Paidex-2B | [pretrain-2b.yaml](../configs/pretrain-2b.yaml) | `models/Qwen3.5-2B/` |
| Paidex-4B | [pretrain-4b.yaml](../configs/pretrain-4b.yaml) | `models/Qwen3.5-4B/` |
| Paidex-9B | [pretrain-9b.yaml](../configs/pretrain-9b.yaml) | `models/Qwen3.5-9B/` |

Set `SIZE` to `2b`, `4b`, or `9b`. Run the commands from the repository root.

```bash
SIZE=4b
CFG="configs/pretrain-$SIZE.yaml"
python -m posttrain.infer --config "$CFG" --checkpoint "weights/$SIZE" --device cuda --check
```

## Training

Prepare the [training data](../data/README.md), original Qwen3.5 weights, and RVQ codebook. Enter a positive number of optimizer updates when prompted.

For distributed training, use the same `MASTER_ADDR` and `MASTER_PORT` on all nodes and assign each node a unique `NODE_RANK` starting at zero.

```bash
read -r -p "Training updates: " STEPS
python -m posttrain.launch --config "$CFG" --max-steps "$STEPS"
```

## Inference

Set `inference.head` to `flow` or `rvq`. Provide a front RGB image, a 58-element state, and a language instruction.

```python
from posttrain.infer import Policy

policy = Policy("configs/pretrain-4b.yaml", device="cuda")
actions = policy.predict({"images": {"front": rgb}, "state": state, "instruction": text}).values
```

## RVQ

Load the pretrained action tokenizer.

```bash
PYTHONPATH=pretrain/rvq python - <<'PYTHON'
from codebook.inference import Joint58Codec
codec = Joint58Codec("weights/rvq/model.safetensors", device="cuda")
PYTHON
```

To train the tokenizer, place the packages, `manifests/train.jsonl`, `heldout_packages.json`, and `validation.npz` under `datasets/video32_full/`. Run preparation once, then launch training on each node.

```bash
python -m posttrain.launch --config configs/rvq.yaml --prepare
read -r -p "Training updates: " STEPS
python -m posttrain.launch --config configs/rvq.yaml --max-steps "$STEPS"
```
