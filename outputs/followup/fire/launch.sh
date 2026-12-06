#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-3} PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup/fire/cache" TRITON_CACHE_DIR="$PWD/work/followup/fire/triton"
here=outputs/followup/fire
raw=${OUT:-work/followup/reproduced/fire}
mkdir -p "$raw"
for stage in trace time check; do
  arms=A,B1,B8,C
  if [ "$stage" = trace ]; then arms=A,B1,B8; fi
  work/venv/bin/python "$here/fire.py" "$stage" --ckpt work/followup/fire/squeezenet.pth --arms "$arms" --out "$raw/$stage" >"$raw/$stage.log" 2>&1
done
