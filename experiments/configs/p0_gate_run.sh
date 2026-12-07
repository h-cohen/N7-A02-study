#!/usr/bin/env bash
# G0 gate runs in parallel on two GPUs (throughput on the fully idle GPU 4; precision on GPU 7).
set -uo pipefail
cd "$(dirname "$0")/../.."
scripts/run.sh scripts/p0_throughput.py --gpu 4 > experiments/logs/p0_throughput.log 2>&1 &
scripts/run.sh scripts/p0_precision.py --gpu 7 > experiments/logs/p0_precision.log 2>&1 &
wait
