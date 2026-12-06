#!/usr/bin/env bash
set -euo pipefail
dest=${OUT:-outputs/followup/mobile/runs}
runner=outputs/followup/mobile/run.sh
mkdir -p "$dest"
run(){
  local setting=$1 job=$2 rep=$3 seq=$4
  shift 4
  local tag="qk-$job-$setting-$rep-$seq"
  bash "$runner" "$setting" "$job" --rep "$rep" --seq "$seq" --out "$dest/$tag" "$@" >"$dest/$tag.log" 2>&1
}
run off trace 0 64 --arms A all
for seq in 64 17; do 
  for setting in on off; do run "$setting" check 0 "$seq" --arms A all one; done
done
for rep in 1 2 3 4 5 6 7; do
 if (( rep % 2 )); then settings=(off on); else settings=(on off); fi
 for setting in "${settings[@]}"; do run "$setting" final "$rep" 64; done
done
