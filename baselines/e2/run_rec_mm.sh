#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
out=$base/runs/e2-rec/rec-mm-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export QILIN_E1_SCENE=recommendation CUDA_VISIBLE_DEVICES=${QR_GPU:-1} PYTHONHASHSEED=2026
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$QR/baselines/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
exec python -u rec_queue.py
