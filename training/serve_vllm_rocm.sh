#!/usr/bin/env bash
set -euo pipefail

# Usage: bash training/serve_vllm_rocm.sh /path/to/merged-model
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 MODEL_PATH" >&2
    exit 2
fi

export MAX_PIXELS=1048576
exec vllm serve "$1" \
    --host "${VLLM_HOST:-0.0.0.0}" \
    --port "${VLLM_PORT:-8000}" \
    --dtype bfloat16 \
    --mm-processor-kwargs '{"max_pixels": 1048576}'
