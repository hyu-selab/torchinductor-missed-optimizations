#!/usr/bin/env bash
set -eu
dest="${CHECKPOINT:-work/followup-attention/checkpoint}"
mkdir -p "$dest"
for f in config.json vocab.txt pytorch_model.bin; do
 curl --fail --location --retry 2 "https://huggingface.co/YituTech/conv-bert-small/resolve/9a11330184f20d78feb3fd45edd1e8dad23205e8/$f" -o "$dest/$f"
done
echo "61638a461bf5546413549d0d1f1646974cb536d97c318c15f2ea14b08ad71ccd  $dest/pytorch_model.bin" | sha256sum --check -
