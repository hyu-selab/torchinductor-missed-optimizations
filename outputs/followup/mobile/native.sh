#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${GPU:-0} TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="$PWD/work/model/deps" TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup/mobile/cache-native-${1}" TRITON_CACHE_DIR="$PWD/work/followup/mobile/triton"
work/venv/bin/python -u outputs/followup/mobile/native.py "$@"
