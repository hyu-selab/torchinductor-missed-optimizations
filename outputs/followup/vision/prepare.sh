#!/bin/bash
# From the experiment workspace. The prior work/venv supplies torch 2.15.0+cu132.
set -eu
dir=work/vision-follow
mkdir -p "$dir/images"
export PYTHONDONTWRITEBYTECODE=1
python3 -m pip install --no-deps --target "$dir/deps" 'torchvision==0.29.2' 'Pillow==13.0.0'
curl -Lf 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth' -o "$dir/mobilenet.pth"
curl -Lf 'https://download.pytorch.org/models/shufflenetv2_x1-5666bf0f80.pth' -o "$dir/shuffle.pth"
curl -Lf 'https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg' -o "$dir/dog.jpg"
vision_commit=f12281517f1b2f6255904639b027c9436f3e5008
for name in astronaut dog2 leaning_tower pottery; do
    curl -Lf "https://raw.githubusercontent.com/pytorch/vision/$vision_commit/gallery/assets/$name.jpg" -o "$dir/images/$name.jpg"
done
sha256sum -c outputs/followup/vision/source/input-sha256.txt
cp outputs/followup/vision/source/env.sh "$dir/env.sh"
