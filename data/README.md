# Paidex Data Preparation

[Paidex](../README.md) · [Hand Representation](#hand-representation) · [Filter and Pack](README.md#filter-and-pack) · [Qwen Annotation](README.md#qwen-annotation) · [Align and Sample](README.md#align-and-sample)

Filter human demonstrations, generate scene and hand captions, and align them with the next 32 action frames.

## Hand Representation

Each hand starts with 21 3D keypoints. Point 0 is the wrist. Points 1–20 form five chains of four points each, from the thumb to the little finger. The [extractor](processing/extract_worker.py) expresses the observation and all 32 future frames in the left camera frame at observation time.

The [hand encoder](../pretrain/src/paidex_pretrain/data/joint58_frame.py) converts each set of 21 points into 29 values.

| Per-hand slice | Values | How they are computed |
| --- | --- | --- |
| `[0:3]` | Wrist position | XYZ of point 0 in meters |
| `[3:9]` | Wrist orientation | First two columns of the rotation matrix. The [palm alignment](../pretrain/src/paidex_pretrain/data/wuji_geometry/planar20.py) fits the motion of points 5, 9, 13 and 17 around the wrist. |
| `[9:29]` | Finger angles | The [Wuji encoder](../pretrain/src/paidex_pretrain/data/wuji_geometry/angle20.py) calibrates the hand from the observation, removes wrist motion and computes four angles per finger in radians. |

The [joint order](../pretrain/src/paidex_pretrain/data/wuji_geometry/chain20.py) is thumb, index, middle, ring and little finger. The thumb uses CMC flexion, CMC abduction, MCP flexion and IP flexion. Each other finger uses MCP flexion, MCP abduction, PIP flexion and DIP flexion.

[Packing](pack.py) concatenates the left hand and then the right hand into a 58D state and stores 32 absolute 58D targets. For continuous pre-training, the [loader](../pretrain/src/paidex_pretrain/data/video32_dataset_release.py) expresses wrist motion relative to the observed wrist, keeps finger angles absolute and appends 9 head-motion values per frame. The resulting target has shape `(32, 67)`.

## Filter and Pack

Set head translation and rotation limits in [the motion filter configuration](processing/configs/data/motion_filter_strict.json) under `stationary_head`. A `null` speed limit disables that check.

Filter EgoScale packages from the repository root. Create [one entry per processed package](../pretrain/README.md#adding-a-dataset) in `packages.jsonl` before packing.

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
