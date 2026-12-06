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
  "$base/launch.sh" "$@" --boundary consumer --out "$raw/$name" >"$raw/$name.log" 2>&1
}
run consumer-trace trace --labels A P A-off mul-all mul-all-off
run consumer-check39 check --seq 39 --labels A mul-all A-off mul-all-off
run consumer-check128 check --seq 128 --labels A mul-all A-off mul-all-off
run continuous-accuracy check --inputs-embeds --seq 39 --labels A mul-all
for i in 8 9 10 11 12; do
  run "consumer-final-$i" final --rep "$i" --labels A P mul-1 mul-all A-off mul-all-off
done
date -u
