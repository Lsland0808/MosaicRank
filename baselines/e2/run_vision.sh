#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
out=$base/runs/e2-vision/search-qwen2vl-v1
mkdir -p "$out"
exec >>"$out/extract.log" 2>&1
exec 9>"$out/vision.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
if [[ -n $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader) ]];then echo "GPU 1 busy, waiting for manual restart";exit 2;fi
python -u extract_visual.py "$out"
