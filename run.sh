#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
  demo) exec python demo.py ;;
  verify) exec python3 verify.py ;;
  test) exec bash test.sh ;;
  setup) shift; exec bash setup-upstream.sh "$@" ;;
  cross) exec bash baselines/repro/queue.sh v100-20261208 cross-only ;;
  dcn|vlm) exec bash baselines/repro/queue.sh v100-recovery-20261209 "$1-only" ;;
  e1-search) target=e1/run_search ;;
  e1-rec) target=e1/run_rec ;;
  vision) target=e2/run_vision ;;
  search-mm) target=e2/run_search_mm ;;
  rec-vision) target=e2/run_rec_vision ;;
  rec-mm) target=e2/run_rec_mm ;;
  joint) target=e2/run_phase1_gpu0 ;;
  g0) target=e3/run_g0 ;;
  sft) target=e3/run_sft_gpu1 ;;
  g3) target=e3/run_g3_gpu0 ;;
  g4) target=e3/run_g4_gpu1 ;;
  g4-short) target=e3/run_g4_short_gpu0 ;;
  ablate-rec) target=phase3/run_rec_gpu0 ;;
  ablate-search) target=phase3/run_search_gpu1 ;;
  benchmark) exec bash baselines/benchmark/run.sh "${2:?rec or search}" "${3:-0}" ;;
  *) echo "Usage: bash run.sh {demo|verify|test|setup|cross|dcn|vlm|e1-search|e1-rec|vision|search-mm|rec-vision|rec-mm|joint|g0|sft|g3|g4|g4-short|ablate-rec|ablate-search|benchmark <rec|search> [GPU]}"; exit 2 ;;
esac
exec bash "baselines/$target.sh"
