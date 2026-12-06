#!/usr/bin/env bash
set -euo pipefail
exec "${GPU_PYTHON:-python3}" -B "$(dirname "$0")/gpu_study.py" single "$@"
