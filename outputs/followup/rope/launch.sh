#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=${GPU:-3} PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup/rope/cache" TRITON_CACHE_DIR="$PWD/work/followup/rope/triton"
here=outputs/followup/rope
raw=${OUT:-work/followup/reproduced/rope}
mkdir -p "$raw"
for stage in trace time check; do
  arms=A,B1,B6,C
  if [ "$stage" = trace ]; then arms=A,B1,B6; fi
  work/venv/bin/python "$here/run.py" "$stage" --ckpt work/followup/rope/stories15M.pt --arms "$arms" --out "$raw/$stage" >"$raw/$stage.log" 2>&1
done
