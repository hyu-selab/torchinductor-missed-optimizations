#!/bin/bash
set -eu
source outputs/survey/code/env.sh
export CUDA_VISIBLE_DEVICES="${GPU:-3}"
base=outputs/survey/extra
mkdir -p "$base"
for key in dropout:tv00 off:tv00-P off:tv03-P off:hf00-Q shape:tv00-P shape:tv03-P shape:hf00-Q shape:hf03-V shape:hf10-V local:{1..5}; do
    test ! -e "$base/${key/:/-}" || continue
    echo "$(date +%s) $key start"
    work/venv/bin/python outputs/survey/code/extra.py "${key%:*}" "${key#*:}" >"$base/${key/:/-}.log" 2>&1 || echo "failed $key"
    echo "$(date +%s) $key end"
done
