#!/bin/bash
set -eu
source outputs/survey/code/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1} EXTRA_OFF=1 SEED_OFFSET=100
d=outputs/survey/extra/b1
mkdir -p "$d"
p=work/venv/bin/python
"$p" outputs/survey/code/extra.py off tv12-P >"$d/trace.log" 2>&1
for i in {1..5};do
  echo "$(date +%s) $i"
  "$p" outputs/survey/code/bench.py tv12-P "$i" "$d/$i" >"$d/$i.log" 2>&1
done
