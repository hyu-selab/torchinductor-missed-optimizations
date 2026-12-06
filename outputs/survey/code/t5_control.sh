#!/bin/bash
set -eu
source outputs/survey/code/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1} EXTRA_OFF=1
d=outputs/survey/extra/t5
mkdir -p "$d"
p=work/venv/bin/python
"$p" outputs/survey/code/extra.py off hf02-V >"$d/trace.log" 2>&1
for i in {1..5};do
  echo "$(date +%s) $i"
  "$p" outputs/survey/code/bench.py hf02-V "$i" "$d/$i" >"$d/$i.log" 2>&1
done
