#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for d in datasets baselines/src baselines/config; do
  [[ ! -e "$d" ]] || { echo "Already exists: $d" >&2; exit 1; }
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rev=299c02667e1dc98dd8e62aa5e13a8e04a9d0363b
git clone --no-checkout "${1:-https://github.com/RED-Search/Qilin.git}" "$tmp/source"
git -C "$tmp/source" checkout "$rev" -- baselines/src baselines/config datasets
git -C "$tmp/source" apply --unidiff-zero "$PWD/upstream.patch"
cp -R "$tmp/source"/baselines/{src,config} baselines/
cp adapters/*.py baselines/src/
cp -R "$tmp/source/datasets" .
