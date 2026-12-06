#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
base=outputs/followup/attention
destination=${1:?Pass a new destination directory as the first argument}
if test -e "$destination"; then
  echo "Destination exists. Provide a new directory." >&2
  exit 2
fi
mkdir -p "$destination/raw"
export ATTENTION_RESULT_DIR
ATTENTION_RESULT_DIR=$(realpath "$destination")
export ATTENTION_RAW_DIR="$ATTENTION_RESULT_DIR/raw"
checkpoint=work/followup-attention/checkpoint
if ! test -s "$checkpoint/pytorch_model.bin"; then "$base/prepare.sh"; fi
sha256sum -c "$base/checkpoint.sha256"
"$base/launch.sh" trace --initial-diagnostics --labels A mul-all view-all --out "$ATTENTION_RAW_DIR/trace-initial" > "$ATTENTION_RAW_DIR/trace-initial.log" 2>&1
"$base/launch.sh" screen --initial-diagnostics --labels A P mul-1 mul-all view-1 view-all --out "$ATTENTION_RAW_DIR/screen" > "$ATTENTION_RAW_DIR/screen.log" 2>&1
"$base/launch.sh" trace --initial-diagnostics --labels A A-off mul-all mul-all-off --out "$ATTENTION_RAW_DIR/target-trace" > "$ATTENTION_RAW_DIR/target-trace.log" 2>&1
"$base/confirm.sh" > "$ATTENTION_RAW_DIR/confirm.log" 2>&1
"$base/consumer-confirm.sh" > "$ATTENTION_RAW_DIR/consumer-confirm.log" 2>&1
python3 "$base/analyze.py"
python3 "$base/inspect_codegen.py"
python3 "$base/audit.py"
