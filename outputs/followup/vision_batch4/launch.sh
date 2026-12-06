#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-3} PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/work/vision-follow/deps" VISION_WORK="$PWD/work/vision-follow"
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup/supp/cache" TRITON_CACHE_DIR="$PWD/work/followup/supp/triton"
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
here=outputs/followup/vision_batch4
out=${OUT:-work/followup/reproduced/vision_batch4}
mkdir -p "$out"
for i in 201 202 203 204 205 206 207; do
  work/venv/bin/python "$here/run.py" final --model se --arms A,S,B,P,A-off,B-off --rep "$i" --batch 4 --blocks 21 --out "$out/rep-$i" >"$out/rep-$i.log" 2>&1
done
