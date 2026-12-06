#!/usr/bin/env bash
set -euo pipefail
py=${MODEL_PYTHON:-work/venv/bin/python}
out=${MODEL_OUT:-outputs/model/runs}
cache=${MODEL_CACHE:-work/model/cache}
checkpoint=${MODEL_CHECKPOINT:-work/model/checkpoint}
export CUDA_VISIBLE_DEVICES=${MODEL_GPU:-2}
export PYTHONPATH="${MODEL_DEPS:-work/model/deps}${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$out" "$cache/triton"
export TRITON_CACHE_DIR="$(realpath "$cache")/triton"
run() {
  local scope="$1" setting="$2" job="$3" rep="$4" seq="$5"
  local dest="$out/$scope-$setting-$job-$rep-$seq"
  mkdir -p "$dest"
  if test -e "$dest/done"; then return; fi
  if test -f "$dest/timings.jsonl" || test -f "$dest/correctness.jsonl"; then
    echo "Incomplete previous run in $dest, choose a new MODEL_OUT" >&2
    return 1
  fi
  export TORCHINDUCTOR_CACHE_DIR="$(realpath "$cache")/$scope-$setting"
  export TORCH_COMPILE_DEBUG_DIR="$(realpath "$cache")/debug"
  nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu --format=csv -i "$CUDA_VISIBLE_DEVICES" > "$dest/gpu-start.csv"
  "$py" outputs/model/run_model.py --scope "$scope" --setting "$setting" --job "$job" --rep "$rep" --seq "$seq" --checkpoint "$checkpoint" --out "$dest" > "$dest/log.txt" 2>&1
  nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu --format=csv -i "$CUDA_VISIBLE_DEVICES" > "$dest/gpu-end.csv"
  touch "$dest/done"
}
if (( $# )); then run "$@"; exit; fi
for scope in head full; do
  for setting in on off; do run "$scope" "$setting" trace 0 64; done
done
for rep in 0 1 2 3 4; do
  if (( rep % 2 )); then order=(off on); else order=(on off); fi
  for scope in head full; do
    for setting in "${order[@]}"; do run "$scope" "$setting" time "$rep" 64; done
  done
done
for scope in head full; do
  for setting in on off; do run "$scope" "$setting" check 0 17; done
done

"$py" outputs/model/eager_ranges.py --checkpoint "$checkpoint" --out "$out/eager-ranges.json"
