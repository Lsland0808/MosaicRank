#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
out=$base/runs/e3-sft/qwen25-3b-sft-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1} PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$QR/baselines/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
exec python -u queue_sft.py
