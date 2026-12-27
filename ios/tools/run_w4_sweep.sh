#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$ROOT/.venv-macos/bin/python"
EVAL="$ROOT/ios/tools/eval_w4_quant.py"
WORK="$ROOT/ios/work"
CASE="${1:-B1}"

mkdir -p "$WORK"

REF="$WORK/ref_${CASE}.npy"
if [[ ! -f "$REF" ]]; then
  echo "[sweep] Freezing BF16 reference for ${CASE}..."
  "$PY" "$EVAL" --case "$CASE" --mode bf16 --save-ref "$REF" --json-out "$WORK/${CASE}_bf16.json"
fi

for MODE in w8a16_g128 w4a16_g128 w4a16_g64 w4a16_ffn_g64 w4a16_mix_g64; do
  echo "[sweep] Evaluating ${CASE} mode=${MODE}..."
  "$PY" "$EVAL" --case "$CASE" --mode "$MODE" --ref "$REF" --json-out "$WORK/${CASE}_${MODE}.json"
done

echo "[sweep] Done. Results saved under $WORK/"
