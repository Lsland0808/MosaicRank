#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
out=$base/runs/e3-g4-short/qwen25-3b-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
trap 'echo "{\"stage\":\"failed\"}" > "$out/status.json"' ERR
export CUDA_VISIBLE_DEVICES=${QR_GPU:-0} PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$QR/baselines/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
if [[ ! -f "$out/complete" ]]; then
    used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
    test "$used" -lt 512
    python -u train_g4.py A-short 2>&1 | tee -a "$out/train.log"
fi
echo '{"stage":"completed"}' > "$out/status.json"
