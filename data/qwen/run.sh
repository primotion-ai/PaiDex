#!/usr/bin/env bash
set -euo pipefail
pipeline_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pipeline_python="${QWEN_PIPELINE_PYTHON:-python3}"
exec "$pipeline_python" "$pipeline_dir/run.py" "$@"
