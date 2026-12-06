#!/bin/bash
set -eu
source outputs/survey/code/env.sh
dest=${1:-outputs/survey/train}
mkdir -p "$dest"
export CUDA_VISIBLE_DEVICES=${GPU:-2}
for k in tv00 tv01 hf04 hf11; do
  work/venv/bin/python outputs/survey/code/train.py "$k" "$dest/$k" >"$dest/$k.log" 2>&1
done
