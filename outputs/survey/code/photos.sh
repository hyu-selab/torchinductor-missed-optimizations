#!/bin/bash
set -eu
source outputs/survey/code/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-3}
mkdir -p work/vision-follow/images outputs/survey/extra
for img in astronaut dog2 pottery leaning_tower;do
 f=work/vision-follow/images/$img.jpg
 test -e "$f" || curl -fLsS --retry 2 "https://raw.githubusercontent.com/pytorch/vision/f12281517f1b2f6255904639b027c9436f3e5008/gallery/assets/$img.jpg" -o "$f"
done
grep '/images/' outputs/followup/vision/source/input-sha256.txt | sha256sum -c -
for k in "$@"; do
 echo "$(date +%s) $k"
 work/venv/bin/python outputs/survey/code/photos.py "$k" >"outputs/survey/extra/photos-$k.log" 2>&1
done
