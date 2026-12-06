#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=${STOCK_OUT:-$here/runs}
mkdir -p "$dest"
export CUDA_VISIBLE_DEVICES=${MODEL_GPU:-1}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/work/cache-appendix}
export TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for arm in A_on B_on C_on A_off B_off; do
  "${PYTHON:-work/venv/bin/python}" "$here/check.py" "$arm" --out "$dest" > "$dest/$arm.log" 2>&1
done
