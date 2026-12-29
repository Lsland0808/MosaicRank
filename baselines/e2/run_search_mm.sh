#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
out=$QR/runs/e2-search/search-mm-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1} OMP_NUM_THREADS=4 PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$busy" ]];then echo "GPU 1 busy";exit 2;fi
exec python -u multimodal.py "$out"
