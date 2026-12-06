#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
: "${PYTHON:?absolute path}" "${CASES_CACHE:?cache directory}" "${CUDA_VISIBLE_DEVICES:?select a GPU}"
export TORCHINDUCTOR_CACHE_DIR="$CASES_CACHE/inductor" TRITON_CACHE_DIR="$CASES_CACHE/triton" OMP_NUM_THREADS=1
for mode in trace time; do
 n=1
 if [ "$mode" = time ]; then n=5; fi
 for ((i=0;i<n;i++)); do
   for case in rope activation; do
     dest="raw/$case/ablation-$mode-$i"; mkdir -p "$dest"
     "$PYTHON" -u ablation.py "$case" "$mode" "$dest" --trial "$i" >"$dest/log.txt" 2>&1
   done
 done
done
mkdir -p raw/activation/targeted_edges
"$PYTHON" -u targeted_edges.py >raw/activation/targeted_edges/log.txt 2>&1
