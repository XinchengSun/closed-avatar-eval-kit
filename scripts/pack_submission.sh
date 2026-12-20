#!/usr/bin/env bash
# 一键质检并打包回传闭源平台评测结果 (pack_submission.sh)
# 用法：bash scripts/pack_submission.sh ./submissions/tavus .
set -euo pipefail
SUB_DIR="${1:?Usage: bash scripts/pack_submission.sh <submission_dir> [kit_dir]}"
KIT_DIR="${2:-.}"
SYS_NAME="$(basename "$SUB_DIR")"

echo "[1/3] Running hard-gate QC validator..."
python3 "$KIT_DIR/scripts/verify_submission.py" --submission-dir "$SUB_DIR" --kit-dir "$KIT_DIR"

echo "[2/3] Checking no API keys/secrets leaked inside submission..."
if grep -rnE "sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9._-]{20,}" "$SUB_DIR" --include="*.json" --include="*.log" --include="*.txt" 2>/dev/null; then
  echo "[ABORT] Potential API key detected in submission! Please redact before packaging." >&2
  exit 1
fi

OUT_TAR="${SYS_NAME}_submission_$(date +%Y%m%d_%H%M).tar.gz"
echo "[3/3] Packing -> $OUT_TAR ..."
tar -czf "$OUT_TAR" -C "$(dirname "$SUB_DIR")" "$SYS_NAME"
echo "[DONE] Ready to hand back: $OUT_TAR ($(du -h "$OUT_TAR" | awk '{print $1}'))"
