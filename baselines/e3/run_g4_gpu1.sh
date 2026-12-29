#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
base=$QR
out=$base/runs/e3-g4/qwen25-3b-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1} PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$QR/baselines/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
trap 'echo "{\"stage\":\"failed\"}" > "$out/status.json"' ERR
for group in A B; do
  if [[ ! -f "$out/$group/complete" ]]; then
    mkdir -p "$out/$group"
    python -u train_g4.py "$group" 2>&1 | tee -a "$out/$group/train.log"
  fi
done
echo '{"stage":"completed"}' > "$out/status.json"
