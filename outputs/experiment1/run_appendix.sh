#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PYTHON:=python3}"
: "${RAW:=$here/raw/appendix}"
: "${CUDA_VISIBLE_DEVICES:=1}"
: "${TORCHINDUCTOR_CACHE_DIR:=$PWD/work/cache-appendix}"
export CUDA_VISIBLE_DEVICES TORCHINDUCTOR_CACHE_DIR TORCHINDUCTOR_COMPILE_THREADS=1
mkdir -p "$RAW"
"$PYTHON" "$here/appendix_gpu.py" verify --output "$RAW/correctness.jsonl" >"$RAW/verify.log" 2>&1
for p in $(seq 0 8); do
    "$PYTHON" "$here/appendix_gpu.py" time --process "$p" --output "$RAW/time-$p.jsonl" >"$RAW/time-$p.log" 2>&1
done
