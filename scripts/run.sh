#!/usr/bin/env bash
# Generic project runner. Uses the pinned venv and keeps all uv/HF caches under
# /data/hadar/radnopt-ssl (the root FS is nearly full).  Unlike
# scripts/phase0/run.sh this does NOT pass `python -I`, so PYTHONPATH=src works
# and project modules import normally.
#
# Usage:
#   scripts/run.sh scripts/make_splits.py [args]
#   scripts/run.sh -m pytest [args]
#   scripts/run.sh -c "import psv; print(psv.__version__)"
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_PROJECT_ENVIRONMENT=/data/hadar/radnopt-ssl/venv
export UV_CACHE_DIR=/data/hadar/radnopt-ssl/uv-cache
export HF_HOME=/data/hadar/radnopt-ssl/hf
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${1:-}" == "-m" || "${1:-}" == "-c" ]]; then
  exec "$HOME/.local/bin/uv" run --frozen python "$@"
fi
exec "$HOME/.local/bin/uv" run --frozen "$@"
