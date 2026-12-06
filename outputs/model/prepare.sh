#!/usr/bin/env bash
set -euo pipefail
# Start from the archived experiment-1 Python/PyTorch environment.
base=${MODEL_WORK:-work/model}
mkdir -p "$base/checkpoint"
python3 -m pip install --target "$base/deps" -r outputs/model/source/model-deps.lock
rev=1f90a6c24c7879273a291d34a849033eba2dbc0f
for name in config.json pytorch_model.bin; do
  curl --fail --location --retry 2 "https://huggingface.co/google/mobilebert-uncased/resolve/$rev/$name" -o "$base/checkpoint/$name"
done
echo "e3468adf28d7c30a6105f8704d199510c7c238484f2fe0fa9b6242b5b0e6a53c  $base/checkpoint/pytorch_model.bin" | sha256sum -c -
cmp "$base/checkpoint/config.json" outputs/model/source/config.json
