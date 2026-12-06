#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
: "${PYTHON:?Set PYTHON to absolute path of CUDA-enabled Python}"
: "${CUDA_VISIBLE_DEVICES:?Select an available GPU}"
: "${CASES_CACHE:?Select a writable directory for temporary compiler caches}"
export TORCHINDUCTOR_CACHE_DIR="$CASES_CACHE/inductor"
export TRITON_CACHE_DIR="$CASES_CACHE/triton"
export OMP_NUM_THREADS=1
raw="$here/raw"
run(){
  local case=$1 stage=$2 dest=$3
  shift 3
  mkdir -p "$dest"
  "$PYTHON" -u run_case.py "$case" "$stage" "$dest" "$@" >"$dest/log.txt" 2>&1
}
for scope in activation rope; do
  for variant in A B; do
    run "$scope" probe "$raw/$scope/probe-$variant" --variant "$variant"
  done
  run "$scope" probe "$raw/$scope/probe-A-diagnostic" --variant A --diagnostic
done
for scope in activation rope; do run "$scope" check "$raw/$scope/check"; done
for pid in 0 1 2 3 4; do
  for scope in activation rope; do run "$scope" time "$raw/$scope/time-$pid" --pid "$pid"; done
done
