#!/usr/bin/env bash
# Run a Python script in the pinned venv with ALL caches/venv under /data/hadar/radnopt-ssl (never the root FS).
# Usage: scripts/phase0/run.sh scripts/phase0/<script>.py [args]     (prefix with CUDA_VISIBLE_DEVICES=<idle idx> if a GPU is needed)
# Do NOT call `uv run` directly: without these three variables uv creates <repo>/.venv and ~/.cache/uv on the root FS.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_PROJECT_ENVIRONMENT=/data/hadar/radnopt-ssl/venv
export UV_CACHE_DIR=/data/hadar/radnopt-ssl/uv-cache
export HF_HOME=/data/hadar/radnopt-ssl/hf
exec "$HOME/.local/bin/uv" run --frozen python -I "$@"
