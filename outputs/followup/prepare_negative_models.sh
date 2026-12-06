#!/usr/bin/env bash
set -euo pipefail
mkdir -p work/followup/fire work/followup/rope
get() {
  local url=$1 path=$2 hash=$3
  if [[ ! -f "$path" ]]; then curl --fail --location --retry 2 "$url" -o "$path"; fi
  echo "$hash  $path" | sha256sum -c -
}
get 'https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth' work/followup/fire/squeezenet.pth b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b
get 'https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.pt' work/followup/rope/stories15M.pt 3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d
get 'https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.model' work/followup/rope/tokenizer.model 9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347
# Rebuild the exact SqueezeNet inputs without redistributing the photograph.
fire=outputs/followup/fire
mkdir -p "$fire/input"
get 'https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg' "$fire/input/dog.jpg" f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a
PYTHONPATH="$PWD/work/vision-follow/deps" work/venv/bin/python "$fire/prepare.py"
echo "37986aa9cd1bb58f957b2c698e0175ea38c8ce06d0240971c83996163a857071  $fire/input/dog192.npy" | sha256sum -c -
echo "75fcb728c55fb50139df8687f17ac7d03422a932211ef17a2a94279e9854cd66  $fire/input/dog224.npy" | sha256sum -c -
