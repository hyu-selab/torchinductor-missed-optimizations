#!/usr/bin/env bash
set -euo pipefail
export GPU=${GPU:-3}
dest=${OUT:-outputs/followup/mobile/runs}
runner=outputs/followup/mobile/native.sh
mkdir -p "$dest"
python3 outputs/followup/mobile/native_gate.py "$dest/native-screen-on-0-64"
run(){
  local s=$1 job=$2 rep=$3 len=$4 tag
  tag=native-$job-$s-$rep-$len
  bash "$runner" "$s" "$job" --rep "$rep" --seq "$len" --out "$dest/$tag" >"$dest/$tag.log" 2>&1
}
for seq in 64 17; do
  for st in on off; do run "$st" check 0 "$seq"; done
done
for rep in 1 2 3 4 5; do
  if (( rep % 2 )); then settings=(off on); else settings=(on off); fi
  for st in "${settings[@]}"; do run "$st" final "$rep" 64; done
done
