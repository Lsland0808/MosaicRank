#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
export QILIN_RUN_ROOT=$base/runs/qilin-234
export QILIN_DATASETS=$QR/data/qilin/datasets
export QILIN_MODELS=$QR/models/qilin-official
export PYTHONPATH="$QR/baselines/e1/deps:$QILIN_RUN_ROOT/setup/site:$QILIN_RUN_ROOT/setup/aio"
export HF_DATASETS_CACHE=$QILIN_RUN_ROOT/cache/datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${QR_GPU:-0}
export CUDA_VISIBLE_DEVICES=${QR_GPU:-0,1}
id=${1:-rec-dual-v1}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]]
out=$base/runs/e1-rec/$id
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/rec.lock"
flock -n 9 || exit 1
python -u queue_rec.py "$out"
