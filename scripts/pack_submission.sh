#!/usr/bin/env bash
# 一键质检 + 严格防密钥泄露扫描(Fail-Closed) + 无压缩高速归档与 SHA-256 校验 (pack_submission.sh v1.3)
# 用法：
#   bash scripts/pack_submission.sh ./submissions/tavus ./eval_ws [closed_full|closed_modular|closed_e2e_only|open_heavy_lossless|auto] [compact|core|full]
set -euo pipefail
SUB_DIR="${1:?Usage: bash scripts/pack_submission.sh <submission_dir> [kit_dir] [eval_scope] [tier]}"
KIT_DIR="${2:-./eval_ws}"
EVAL_SCOPE="${3:-auto}"
TIER="${4:-compact}"

SUB_ABS="$(cd "$SUB_DIR" && pwd -P)"
KIT_ABS="$(cd "$KIT_DIR" && pwd -P)"
SYS_NAME="$(basename "$SUB_ABS")"
VERIFIER="$KIT_ABS/scripts/verify_submission.py"

if [[ ! -f "$VERIFIER" ]]; then
  echo "[ERROR] Missing hard-gate validator: $VERIFIER (check kit_dir argument)." >&2
  exit 2
fi

PY_BIN="$(command -v python3 || command -v python)"

echo "[1/3] Running hard-gate QC validator (scope=$EVAL_SCOPE, tier=$TIER)..."
"$PY_BIN" "$VERIFIER" \
  --submission-dir "$SUB_ABS" \
  --kit-dir "$KIT_ABS" \
  --eval-scope "$EVAL_SCOPE" \
  --tier "$TIER"

echo "[2/3] Scanning for leaked API keys / JWTs / tokens across all text files (fail-closed)..."
"$PY_BIN" - "$SUB_ABS" <<'PYEOF'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
TEXT_EXTS = {".json", ".jsonl", ".log", ".txt", ".yaml", ".yml", ".env", ".py", ".sh", ".csv", ".md", ".ini", ".toml"}
PATTERNS = [
    ("OpenAI/Anthropic sk-", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("Nuance nk_/st_", re.compile(r"\b(?:nk|st)_[A-Za-z0-9_-]{12,}")),
    ("HuggingFace hf_", re.compile(r"\bhf_[A-Za-z0-9]{16,}")),
    ("GitHub ghp_/pat", re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{16,}")),
    ("Bearer token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}")),
    ("API Key / Secret field", re.compile(r"""(?i)(?:x-api-key|api[_-]?key|api[_-]?secret|session[_-]?token|livekit_client_token|liveavatar_api_key|tavus_api_key|anam_api_key|bey_api_key|nuance_api_key)["']?\s*[:=]\s*["']?[A-Za-z0-9._-]{16,}""")),
]
hits = []
for p in sorted(root.rglob("*")):
    if not p.is_file() or p.name.startswith("._"):
        continue
    if p.suffix.lower() not in TEXT_EXTS and not p.name.startswith(".env"):
        continue
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"[ABORT] Failed reading {p}: {e}", file=sys.stderr)
        sys.exit(2)
    for label, rx in PATTERNS:
        m = rx.search(txt)
        if m:
            hits.append((str(p.relative_to(root)), label, m.group(0)[:12] + "..."))
if hits:
    for rel, label, sample in hits:
        print(f"[LEAK] {rel}: matched {label} ({sample})", file=sys.stderr)
    print("[ABORT] Potential API key / JWT / secret detected in submission! Please redact before packaging.", file=sys.stderr)
    sys.exit(1)
print("[OK] Secret scan clean (0 leaks across text files).")
PYEOF

OUT_TAR="${SYS_NAME}_${TIER}_submission_$(date +%Y%m%d_%H%M).tar"
echo "[3/3] Packing clean uncompressed archive (MP4 already H.264-encoded) -> $OUT_TAR ..."
COPYFILE_DISABLE=1 tar \
  --exclude="._*" \
  --exclude=".DS_Store" \
  --exclude="_*.wav" \
  --exclude="_anam_avatar_cache.json" \
  -cf "$OUT_TAR" \
  -C "$(dirname "$SUB_ABS")" "$SYS_NAME"

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$OUT_TAR" > "${OUT_TAR}.sha256"
elif command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$OUT_TAR" > "${OUT_TAR}.sha256"
fi
echo "[DONE] Ready to hand back: $OUT_TAR ($(du -h "$OUT_TAR" | awk '{print $1}'))"
[[ -f "${OUT_TAR}.sha256" ]] && echo "[SHA256] $(cat "${OUT_TAR}.sha256")"
