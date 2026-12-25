# Paidex-Instruction Following

[Dataset](https://huggingface.co/lsy2021/Paidex/tree/main/benchmark) · [Download ZIP](https://huggingface.co/lsy2021/Paidex/resolve/main/benchmark/Paidex-Instruction%20Following.zip) · [Checkpoints](../pretrain/README.md#load-checkpoint)

Given the same image and initial hand pose, does the predicted motion change when the instruction names a different hand or object?

## Data source

The images, camera intrinsics and observed hand keypoints come from the [Apple EgoDex test split](https://github.com/apple-aiml-research/ml-egodex#dataset-access-and-download) ([Hoque et al., 2025](https://arxiv.org/abs/2505.11709), [CC BY-NC-ND](https://github.com/apple-aiml-research/ml-egodex#license)). Paidex selected 1,000 frames from 698 videos and added paired instructions, dense captions, target boxes and scoring rules. Each record in `pairs.jsonl` lists the original video and HDF5 filenames and the frame index.

| Test | Pairs | What changes | What stays fixed |
| --- | ---: | --- | --- |
| Hand selection | 500 | Left or right hand | Target object |
| Target selection | 500 | Target object | Acting hand |

## Download and verify

Run from the repository root after [installation](../README.md#installation). The ZIP includes all images and hand inputs.

```bash
mkdir -p datasets
curl -fL 'https://huggingface.co/lsy2021/Paidex/resolve/main/benchmark/Paidex-Instruction%20Following.zip' -o datasets/paidex-if.zip
python -m zipfile -e datasets/paidex-if.zip datasets
python -m evaluation.dataset --data datasets/paidex-if
```

## Run Paidex

Follow the [base model setup](../pretrain/README.md#load-checkpoint) for 2B, 4B or 9B. For example, use `weights/4b/model.safetensors` and the Qwen3.5-4B processor and configuration for the following run. Choose `rvq` to evaluate discrete predictions with `weights/rvq/model.safetensors`. Use a new run directory for each experiment.

```bash
SIZE=4b
HEAD=flow
DATA=datasets/paidex-if
RUN="runs/paidex-if-$SIZE-$HEAD"
python -m evaluation.predict --config "configs/pretrain-$SIZE.yaml" \
  --head "$HEAD" --data "$DATA" --output "$RUN/predictions"
python -m evaluation.score --data "$DATA" \
  --predictions "$RUN/predictions" --output "$RUN/scores"
```

For a quick check covering both tests, append `--limit 4` to the prediction command. Scoring requires all 1,000 predictions.

## Scoring

Each pair shares one observation and four random seeds. For each seed, predict both commands using their exact `instruction` and `subtask` text. Each prediction covers 32 frames at 30 Hz. Only the current image, observed hand state and text go to the model.

- **Hand selection.** Average the displacement of all 21 points from the initial pose over 32 frames for each hand. The requested hand must move at least 1 cm and at least 0.5 cm more than the other hand.
- **Target selection.** Track the centroid of the five fingertips. Its mean displacement must reach 1 cm in 3D and 5 pixels in the 960 × 540 image. The projected motion must lie within 45° of the requested box center and favor it over the other center by at least 20% of the angle between the two bearings. Exclude ambiguous geometry when the bearings differ by less than 15°, either center is within 5 pixels of the starting centroid, or its projection is invalid.

A seed passes only when **both commands pass**. Average the four outcomes per pair, then average scorable pairs separately for each test. Invalid predictions and insufficient motion count as failures. Missing files stop evaluation. See `policy.json` for the thresholds.

Read `factors.hand.paired_evidence_tendency_rate` and `factors.target.paired_evidence_tendency_rate` in `scores/summary.json` as fractions from 0 to 1. The report includes coverage and failure counts. `scores/pairs.jsonl` lists each seed's outcome. These metrics measure short-term motion response. They cannot verify grasp success or task completion.

## Evaluate another policy

For each record in `pairs.jsonl`, use `input_index` to select the initial pose from `inputs.npz`. Save one NumPy file named `<observation_id>.npz` per pair and run the same scoring command. Use numeric arrays and Unicode strings without pickled objects.

| Key | Value |
| --- | --- |
| `observation_id` | Scalar observation ID |
| `condition_ids` | Two condition IDs in prediction order |
| `seeds` | Four integers in the supplied `paired_seed_ids` order |
| `points_camera` | Floating point array of shape `(4, 2, 32, 2, 21, 3)` ordered by seed, condition, frame, hand (left then right), [keypoint](../data/README.md#hand-representation) and XYZ in meters in the initial camera frame |
