#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${READABLE_MIMIC_ROOT:?Set READABLE_MIMIC_ROOT to the readable-mimic checkout on this server}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv sync --project runtimes/genesis --locked
uv run --project runtimes/genesis python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name())'
uv run --project runtimes/genesis python -m acp_stairs.genesis_train prepare \
    --readable-mimic-root "$READABLE_MIMIC_ROOT"
uv run --project runtimes/genesis python -u -m acp_stairs.genesis_train train \
    --device cuda:0 --num-envs "${NUM_ENVS:-4096}" --iterations "${ITERATIONS:-5000}" \
    --readable-mimic-root "$READABLE_MIMIC_ROOT" "$@"
