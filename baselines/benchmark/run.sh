#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
source ../phase3/environment.sh
case "$1" in rec|search) ;; *) exit 2 ;; esac
out=$base/runs/benchmark/qilin-v1/$1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
trap 'echo "{\"stage\":\"failed\"}" > "$out/status.json"' ERR
export CUDA_VISIBLE_DEVICES="$2"
used=$(nvidia-smi -i "$2" --query-gpu=memory.used --format=csv,noheader,nounits)
test "$used" -lt 512
test -z "$(nvidia-smi -i "$2" --query-compute-apps=pid --format=csv,noheader)"
git rev-parse HEAD
"$python_bin" -u run_benchmark.py "$1"
