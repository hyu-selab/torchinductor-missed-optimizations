#!/usr/bin/env bash
set -euo pipefail
root="${FALCON_RESULTS:-outputs/falcon/raw}"
mkdir -p "$root" work/falcon/cache
export PYTHONPATH="${FALCON_DEPS:-work/model/deps}${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${FALCON_GPU:-0}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/falcon/cache"
export TRITON_CACHE_DIR="$PWD/work/falcon/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
py="${FALCON_PYTHON:-work/venv/bin/python}"
run() {
  local scope=$1 job=$2 rep=$3 seq=$4
  local label="$scope-$job-$rep-$seq"
  if [[ -f "$root/$label/done" ]]; then return 0; fi
  if [[ -d "$root/$label" ]]; then echo "Incomplete run in $root/$label. Preserve it and select a new FALCON_RESULTS or move it before retry." >&2; return 1; fi
  nvidia-smi --query-gpu=index,uuid,pstate,clocks.sm,temperature.gpu,memory.used,utilization.gpu --format=csv -i "$CUDA_VISIBLE_DEVICES" > "$root/$label-gpu-start.csv"
  "$py" outputs/falcon/run.py "$scope" "$job" --rep "$rep" --seq "$seq" --out "$root/$label" >"$root/$label.log" 2>&1
  nvidia-smi --query-gpu=index,uuid,pstate,clocks.sm,temperature.gpu,memory.used,utilization.gpu --format=csv -i "$CUDA_VISIBLE_DEVICES" > "$root/$label-gpu-end.csv"
  touch "$root/$label/done"
}
if (( $# )); then run "$@"; exit; fi
run qkv trace 0 32
run qkv verify 0 32
run full trace 0 32
run full verify 0 32
for rep in 0 1 2 3 4; do run qkv time "$rep" 32; run full time "$rep" 32; done
run qkv verify 0 17
run full verify 0 17
