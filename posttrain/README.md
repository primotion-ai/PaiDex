# Paidex Post-Training

[Paidex](../README.md) · [Checkpoints](README.md#load-checkpoint) · [Evaluation](README.md#evaluation-guide) · [Hand Adaptation](#hand-adaptation) · [Training](README.md#training)

All three benchmarks use the same training and inference commands. Choose a benchmark below, then run the commands from the repository root in the [main environment](../README.md#installation).

## Load Checkpoint

| Benchmark | Checkpoint | `TASK` |
| --- | --- | --- |
| HandsOn | [Paidex-HandsOn](https://huggingface.co/lsy2021/Paidex/tree/main/weights/handson) | `handson` |
| DexJoCo-X | [Paidex-DexJoCo-X](https://huggingface.co/lsy2021/Paidex/tree/main/weights/dexjoco-x) | `dexjoco-x` |
| Bench2Dex | [Paidex-Bench2Dex](https://huggingface.co/lsy2021/Paidex/tree/main/weights/bench2dex) | `bench2dex` |

Download `model.safetensors` from the checkpoint link above and save it in `weights/$TASK/`. Set `TASK` in the example below to match your benchmark.

Put the Qwen3.5-4B configuration, tokenizer, image processor, and chat template in `models/Qwen3.5-4B/`.

```bash
TASK=handson
CFG="configs/$TASK.yaml"
python -m posttrain.infer --config "$CFG" --checkpoint "weights/$TASK" --device cuda --check
```

## Evaluation Guide

Set `TASK` in the [load command](README.md#load-checkpoint) and use the same shell for inference. Save the state under `state` and each RGB image under its camera name in `observation.npz`. Put the remaining fields in `observation.json`.

### HandsOn

Use `TASK=handson` with [handson.yaml](../configs/handson.yaml). Supply a 52-element state, RGB images named `front`, `wrist_left`, and `wrist_right`, and an `instruction` in JSON. The policy returns a 52-element command. [Run inference](README.md#run-inference)

### DexJoCo-X

Use `TASK=dexjoco-x` with [dexjoco-x.yaml](../configs/dexjoco-x.yaml). Supply a `(2, 31)` state in right–left order and 256 × 256 RGB images named `front` and `wrist_right`. Add `wrist_left` for bimanual tasks.

Set `hand`, `task_id`, and the scene’s `contract` object in JSON. The policy returns a `(2, 28)` command. [Run inference](README.md#run-inference)

### Bench2Dex

Use `TASK=bench2dex` with [bench2dex.yaml](../configs/bench2dex.yaml). Supply joint positions and RGB images named `cam_stereo_left`, `cam_wrist_left`, and `cam_wrist_right`. Set `task_id` and `instruction` in JSON. Optional fields are `names` and `robot`. [Run inference](README.md#run-inference)

### Run Inference

Run one observation through the policy and save the first command in the benchmark's native format.

```bash
python -m posttrain.infer --config "$CFG" \
  --input observation.npz --metadata observation.json --output command.npy
```

For simulator integration, combine the JSON fields with `state` and an `images` dictionary in `obs`. Pass the latest state to `plan.command` at each time step.

Request a new plan after `plan.length` commands and increment `query_index`. Reset it to zero at the start of each episode.

```python
from posttrain.infer import Policy

policy = Policy("configs/handson.yaml", device="cuda")
plan = policy.predict(obs, episode_seed=seed, query_index=0)
command = plan.command(0, obs["state"])
```

## Hand Adaptation

The pretrained model uses [9 wrist values and 20 finger angles per hand](../data/README.md#hand-representation). Each benchmark adapter maps its native state and commands to the policy.

| Benchmark | Adaptation |
| --- | --- |
| [HandsOn](adapters/handson/handson_ae/encoding.py) | Reorder the hands and convert wrist rotation vectors to 6D rotations, keeping all 20 finger channels per hand. |
| [Bench2Dex](adapters/bench2dex/geometry/codec.py) | Map robot joints to shared channels using each robot's joint order and signs. Apply task masks and restore fixed joints when decoding. |
| [DexJoCo-X](adapters/dexjocox/native.py) | Initialize separate state and action MLPs for each hand design from the pretrained layers. Map observed joints and commanded actuators separately when their counts differ. |

### Sharpa Wave with 22 Finger Channels

Sharpa Wave uses 22 finger channels per hand. Keep the 9 wrist values and initialize the two extra finger channels by copying pretrained MLP weights. The [slot mapping](adapters/dexjocox/slots.py) lists the source Wuji channel for each Sharpa channel, using zero-based indices.

```python
sharpa_wave = [0, 1, 2, 1, 3] + list(range(4, 16)) + [16, 16, 17, 18, 19]
```

Wuji channels `1` and `16` each initialize two Sharpa channels. [The adapter](adapters/dexjocox/native.py) copies the corresponding input columns, output rows and output biases. Each copy trains independently. The two hands together use `2 × (9 + 22) = 62` policy values.

## Training

Training starts from `weights/4b/model.safetensors`. Place the dataset in the directory specified by `data.data_root`. Run `--prepare` once, then launch training on [each node](../pretrain/README.md#training).
The default number of updates is 30,000 for Bench2Dex, 70,000 for HandsOn, and 60,000 for DexJoCo-X. Override it with `--max-steps N` or `PAIDEX_MAX_STEPS`.

```bash
python -m posttrain.launch --config "$CFG" --prepare
python -m posttrain.launch --config "$CFG"
```
