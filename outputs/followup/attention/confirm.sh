#!/usr/bin/env bash
set -eu
base=outputs/followup/attention
raw="${ATTENTION_RAW_DIR:-$base/raw}"
run() {
  name=$1
  shift
  if test -f "$raw/$name/done"; then return; fi
  date -u
  echo "$name"
  "$base/launch.sh" "$@" --out "$raw/$name" >"$raw/$name.log" 2>&1
}
run check128 check --initial-diagnostics --seq 128 --labels A P mul-1 mul-all A-off mul-all-off
run check39 check --initial-diagnostics --seq 39 --labels A P mul-1 mul-all A-off mul-all-off
for i in 1 2 3 4 5 6 7; do
  diagnostics=()
  if test "$i" -le 4; then diagnostics+=(--initial-diagnostics); fi
  run "final-$i" final "${diagnostics[@]}" --rep "$i" --labels A P mul-1 mul-all A-off mul-all-off
done
date -u
