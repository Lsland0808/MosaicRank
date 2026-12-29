#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
source environment.sh
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1}
scene=search
out="$base/runs/phase3/performance-v1/$scene"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
trap 'echo "{\"stage\":\"failed\"}" > "$out/status.json"' ERR
used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
test "$used" -lt 512
"$python_bin" -u "queue_$scene.py"
