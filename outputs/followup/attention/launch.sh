#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD/work/model/deps"
export CUDA_VISIBLE_DEVICES="${GPU:-2}" TORCHINDUCTOR_COMPILE_THREADS=3 OMP_NUM_THREADS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup-attention/cache" TRITON_CACHE_DIR="$PWD/work/followup-attention/triton"
work/venv/bin/python -u outputs/followup/attention/run.py "$@"
