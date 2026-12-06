#!/usr/bin/env bash
set -euo pipefail
rev=e4b9872bb803165eb22f0a867d4e6a64d34fce19
ckpt=work/falcon/checkpoint
mkdir -p "$ckpt"
if [[ ! -d work/model/deps/transformers ]]; then
  python3 -m pip install --target work/model/deps -r outputs/model/source/model-deps.lock
fi
for file in config.json pytorch_model.bin; do
  if [[ ! -e "$ckpt/$file" ]]; then
    curl --fail --location --retry 2 --continue-at - "https://huggingface.co/tiiuae/falcon-rw-1b/resolve/$rev/$file" -o "$ckpt/$file.part"
    mv "$ckpt/$file.part" "$ckpt/$file"
  fi
done
cmp outputs/falcon/config.json "$ckpt/config.json"
sha256sum --check outputs/falcon/weights.sha256
