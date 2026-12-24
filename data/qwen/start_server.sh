#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the one GPU index or UUID assigned to this worker}"
: "${MODEL_PATH:?Set MODEL_PATH to the local Qwen3.8-27B model directory}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo 'This server uses one GPU (tensor parallel size 1); start one server per assigned GPU.' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${VLLM_PYTHON:-python3}" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" --served-model-name "${SERVED_MODEL_NAME:-Qwen3.8-27B}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18112}" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN:-65536}" --max-num-seqs "${MAX_NUM_SEQS:-256}" --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}" --limit-mm-per-prompt '{"image":40,"video":1}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2097152,"shortest_edge":65536}}' \
  --skip-mm-profiling --no-enable-log-requests \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}' \
  --mm-processor-cache-gb 0 --mamba-cache-mode align "$@"
