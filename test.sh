#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/baselines"
export PYTHONPATH="$PWD/../adapters${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in e1 e2 e3 phase3 benchmark repro; do
 (cd "$d"; python -m pytest -q --tb=short) || exit 1
done
