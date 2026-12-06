#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${MODEL_GPU:-2}
export PYTHONPATH="${MODEL_DEPS:-work/model/deps}${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TORCHINDUCTOR_CACHE_DIR="$(realpath -m "${SENSITIVITY_CACHE:-work/model/sensitivity-cache}")"
export TRITON_CACHE_DIR="$(realpath -m "${MODEL_CACHE:-work/model/cache}")/triton"
py=${MODEL_PYTHON:-work/venv/bin/python}
for rep in 0 1 2 3 4; do
  dir="${SENSITIVITY_OUT:-outputs/model/sensitivity/runs}/$rep"
  mkdir -p "$dir"
  if test -f "$dir/done"; then continue; fi
  if test -f "$dir/compile.jsonl"; then echo "Partial run exists, select a new SENSITIVITY_OUT" >&2; exit 1; fi
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,utilization.gpu,clocks.sm,memory.used --format=csv > "$dir/gpu-start.csv"
  "$py" outputs/model/sensitivity/run.py --checkpoint "${MODEL_CHECKPOINT:-work/model/checkpoint}" --rep "$rep" --out "$dir" > "$dir/log.txt" 2>&1
  touch "$dir/done"
done
