# Paidex Pre-Training

[Paidex](../README.md) · [Checkpoints](README.md#load-checkpoint) · [Add a Dataset](#adding-a-dataset) · [Training](README.md#training) · [Inference](README.md#inference) · [RVQ](README.md#rvq)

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

## Adding a Dataset

Paidex reads a shared Video32 index. Each sample pairs one 448 × 448 RGB image and a [58D hand state](../data/README.md#hand-representation) with the next 32 action frames, head poses and aligned captions.

1. **Prepare the source.** For EgoScale, run the [extractor](../data/README.md#filter-and-pack). For another format, convert it to the same package layout or adapt [`convert()`](../data/pack.py) to produce the same sample fields and timestamps.
2. **List the packages.** Add one line per retained package to `packages.jsonl`. Replace the example `folder` with the extractor's `output_directory`. For EgoScale, use the path before `/videos/` relative to the annotation root as `source_key`. It must match the caption database key.

   ```json
   {"bundle":"previous","folder":"runs/processed/packages/ab/<package-id>","source_key":"session_01/task_01"}
   ```

3. **Choose a bundle.** The [packer](../data/pack.py) reads `video32_bundles` from the [4B configuration](4b/config/data.yaml). Use `previous`, `remaining` or `egoscale_*` for EgoScale, `egostandard` for EgoStand and `human_*` for human video packages. For a new bundle, assign a unique name and an unused `pack_id_offset` that is a multiple of `2^40`. Keep the mapping consistent across [2B](2b/config/data.yaml), [4B](4b/config/data.yaml) and [9B](9b/config/data.yaml).
4. **Build the index.** Sort packages by bundle offset. [Pack all sources](../data/README.md#filter-and-pack) into a fresh directory, then [align captions and sample](../data/README.md#align-and-sample). Set `data_root` in the selected model's `data.yaml` to that directory. The launcher reads `sampled/train.jsonl` and `sampled/packs.npy`. Use a fresh training output directory when the index changes.

If you add a new EgoScale bundle, also register its offset index (`pack_id_offset >> 40`) in [the sampler](../data/sample.py) to retain at least one labeled sample per pack.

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
