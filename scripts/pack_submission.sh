#!/usr/bin/env bash
# 一键质检 + 防密钥泄露扫描 + 无压缩高速归档与 SHA-256 校验 (pack_submission.sh v1.2)
# 用法：
#   bash scripts/pack_submission.sh ./submissions/tavus ./eval_ws [closed_full|closed_modular|closed_e2e_only|open_heavy_lossless|auto] [compact|core|full]
set -euo pipefail
SUB_DIR="${1:?Usage: bash scripts/pack_submission.sh <submission_dir> [kit_dir] [eval_scope] [tier]}"
KIT_DIR="${2:-./eval_ws}"
EVAL_SCOPE="${3:-auto}"
TIER="${4:-compact}"

SUB_ABS="$(cd "$SUB_DIR" && pwd -P)"
SYS_NAME="$(basename "$SUB_ABS")"

echo "[1/3] Running hard-gate QC validator (scope=$EVAL_SCOPE, tier=$TIER)..."
python3 "$KIT_DIR/scripts/verify_submission.py" \
  --submission-dir "$SUB_ABS" \
  --kit-dir "$KIT_DIR" \
  --eval-scope "$EVAL_SCOPE" \
  --tier "$TIER"

echo "[2/3] Scanning for leaked API keys / JWTs / secrets across submission files..."
if grep -rnE \
  "sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9._-]{20,}|[Xx]-[Aa][Pp][Ii]-[Kk][Ee][Yy][\"':= ]+[A-Za-z0-9._-]{16,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}" \
  "$SUB_ABS" \
  --include="*.json" --include="*.jsonl" --include="*.log" --include="*.txt" \
  --include="*.yaml" --include="*.yml" --include="*.env" --include="*.py" 2>/dev/null; then
  echo "[ABORT] Potential API key / JWT / secret detected in submission! Please redact before packaging." >&2
  exit 1
fi

OUT_TAR="${SYS_NAME}_${TIER}_submission_$(date +%Y%m%d_%H%M).tar"
echo "[3/3] Packing uncompressed archive (MP4 already H.264-encoded) -> $OUT_TAR ..."
tar -cf "$OUT_TAR" -C "$(dirname "$SUB_ABS")" "$SYS_NAME"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$OUT_TAR" > "${OUT_TAR}.sha256"
elif command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$OUT_TAR" > "${OUT_TAR}.sha256"
fi
echo "[DONE] Ready to hand back: $OUT_TAR ($(du -h "$OUT_TAR" | awk '{print $1}'))"
[[ -f "${OUT_TAR}.sha256" ]] && echo "[SHA256] $(cat "${OUT_TAR}.sha256")"
