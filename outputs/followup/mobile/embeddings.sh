#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${GPU:-3} TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="$PWD/work/model/deps" TORCHINDUCTOR_CACHE_DIR="$PWD/work/followup/mobile/cache-embeddings" TRITON_CACHE_DIR="$PWD/work/followup/mobile/triton"
work/venv/bin/python -u outputs/followup/mobile/embeddings.py "$@"
