#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PYTHON:=python3}"
: "${RAW:=$here/raw}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${TORCHINDUCTOR_CACHE_DIR:=$PWD/work/cache0}"
export CUDA_VISIBLE_DEVICES TORCHINDUCTOR_CACHE_DIR TORCHINDUCTOR_COMPILE_THREADS=1
mkdir -p "$RAW"
for p in $(seq 0 8); do
    "$PYTHON" "$here/run.py" time --process "$p" --output "$RAW/time-$p.jsonl" >"$RAW/time-$p.log" 2>&1
done
