#!/bin/bash
# Run from the experiment workspace after prepare.sh.
set -eu
source work/vision-follow/env.sh
out=${1:-"work/vision-follow/reproduce-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir "$out"
echo "Writing independent confirmations to $out"
for r in $(seq 101 109); do
    d="$out/confirm-$r"
    work/venv/bin/python outputs/followup/vision/run.py final --model se --arms A,S,B,P,A-off,B-off --batch 1 --rep "$r" --blocks 21 --out "$d" >"$d.log" 2>&1
done
