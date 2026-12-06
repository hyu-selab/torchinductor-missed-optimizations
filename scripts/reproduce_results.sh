#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/verify_artifact.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH PYTHONOPTIMIZE
p=python3
if [[ -x .venv-cpu/bin/python ]]; then p=.venv-cpu/bin/python; fi
"$p" -B analysis/replay.py
"$p" -B analysis/extended.py
"$p" -B analysis/preliminary.py
bash scripts/verify_artifact.sh
echo "Reproduction succeeded. Inspect build/extended, build/historical and build/preliminary."
