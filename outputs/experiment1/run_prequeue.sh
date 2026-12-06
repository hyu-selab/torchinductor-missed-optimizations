#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PYTHON:=python3}"
: "${RAW:=$here/raw/prequeue}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${TORCHINDUCTOR_CACHE_DIR:=$PWD/work/cachepq}"
export CUDA_VISIBLE_DEVICES TORCHINDUCTOR_CACHE_DIR TORCHINDUCTOR_COMPILE_THREADS=1
mkdir -p "$RAW"
for i in $(seq 0 8); do
   "$PYTHON" "$here/prequeue.py" "$@" --process "$i" --output "$RAW/time-$i.jsonl" > "$RAW/time-$i.log" 2>&1
done
