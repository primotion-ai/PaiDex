# Paidex Data Preparation

[Paidex](../README.md) · [Filter and Pack](README.md#filter-and-pack) · [Qwen Annotation](README.md#qwen-annotation) · [Align and Sample](README.md#align-and-sample)

Filter human demonstrations, generate scene and hand captions, and align them with the next 32 action frames.

## Filter and Pack

Set head translation and rotation limits in [the motion filter configuration](processing/configs/data/motion_filter_strict.json) under `stationary_head`. A `null` speed limit disables that check.

Filter EgoScale packages from the repository root. Create one entry per package in `packages.jsonl` with the output directory in `folder` and the video key in `source_key`.

```bash
python data/processing/extract.py datasets/egoscale/example runs/processed
PYTHONPATH=pretrain/src:pretrain/runtime python data/pack.py packages.jsonl datasets/video32
```

## Qwen Annotation

The [annotation config](qwen/continuous/config.json) reads videos from `datasets/human/` and `datasets/egoscale/`.

Place the Qwen3.8-27B weights and processor in `models/Qwen3.8-27B/`. The server uses a separate environment. Set `PAIDEX_GPU_IDS` to a comma-separated list of device IDs and run these commands in the [main environment](../README.md#installation).

```bash
python3.11 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r environments/qwen-server.txt
export VLLM_PYTHON="$PWD/.venv-qwen/bin/python"
export PAIDEX_MODEL_PATH="$PWD/models/Qwen3.8-27B"
python data/qwen/continuous/manage.py init
python data/qwen/continuous/manage.py supervise --gpus "${PAIDEX_GPU_IDS:?Set the annotation device IDs}"
```

## Align and Sample

After annotation, open another terminal in the main environment to export captions, align them with action windows, and sample training data.

```bash
mkdir -p runs
D=datasets/video32
python data/qwen/continuous/manage.py export --out runs/captions.sqlite
python data/qwen/align.py runs/captions.sqlite "$D/chunks.jsonl" "$D/text_overlays/stream.sqlite" runs/missing.jsonl
g++ -O3 -shared -fPIC data/select.cpp -o data/sampling.so
PYTHONPATH=pretrain/src python data/sample.py "$D" --overlay "$D/text_overlays/stream.sqlite"
```
