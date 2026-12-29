#!/usr/bin/env bash
QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
set -euo pipefail
cd "$(dirname "$0")"
runs=$QR/runs
out=$runs/e2-vision/rec-qwen2vl-v1
prev=$runs/e2-search/search-mm-v1
mkdir -p "$out"
exec >>"$out/extract.log" 2>&1
exec 9>"$out/vision.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=${QR_GPU:-1} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
py=python
[[ ! -f "$out/vision.done" ]] || exit 0
trap 'echo "startup failed at line $LINENO"; echo "{\"state\":\"failed\",\"reason\":\"startup line $LINENO\"}" > "$out/status.json"' ERR
test -f "$prev/complete"
"$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("stage") != "completed")' "$prev/status.json"
while true; do
    busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
    [[ -n "$busy" ]] || break
    echo '{"state":"waiting_gpu1"}' > "$out/status.json"
    sleep 60
done
echo '{"state":"preflight"}' > "$out/status.json"
exec "$py" -u extract_visual.py "$out" --rec
