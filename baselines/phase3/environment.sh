QR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
base=$QR
export PYTHONPATH="$QR/baselines/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python_bin=python
