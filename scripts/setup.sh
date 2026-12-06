#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:---cpu}" in
  --cpu)
    python3 -c 'import sys; assert sys.version_info >= (3,11), "Use Python 3.11 or later"'
    python3 -m venv --without-pip .venv-cpu
    .venv-cpu/bin/python -c 'import ast, csv, hashlib, statistics; print("CPU analysis uses only the standard library.")'
    ;;
  --gpu)
    p=${PYTHON314:-python3.14}
    "$p" -m venv --without-pip .venv-gpu
    v="$PWD/.venv-gpu/bin/python"
    "$p" -m pip --python "$v" install -r outputs/environment/requirements.txt
    overlay="$PWD/.venv-gpu/study-packages"
    "$p" -m pip --python "$v" install --no-deps --upgrade --target "$overlay" -r outputs/model/source/model-deps.lock torchvision==0.29.2 Pillow==13.0.0 timm==1.0.31
    printf 'import sys; sys.path.insert(0, %s)\n' "$("$v" -c 'import sys; print(repr(sys.argv[1]))' "$overlay")" > "$("$v" -c 'import site;print(site.getsitepackages()[0])')/study.pth"
    "$v" - <<'PY'
import torch, triton, torchvision, timm, transformers, PIL
print(torch.__version__,torch.version.git_version,triton.__version__,torchvision.__version__,timm.__version__,transformers.__version__,PIL.__version__)
assert torch.__version__ == '2.15.0+cu132' and torch.version.git_version == 'd0f2af8b66b20da4baa50644c0cd3f887a2eae2e'
assert torch.cuda.is_available(), 'The CUDA runtime could not access a GPU'
print(torch.cuda.get_device_name(0))
PY
    ;;
  *) echo "Usage: bash scripts/setup.sh [--cpu|--gpu]" >&2; exit 2 ;;
esac
