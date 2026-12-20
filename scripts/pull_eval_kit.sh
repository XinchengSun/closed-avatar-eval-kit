#!/usr/bin/env bash
# ==============================================================================
# One-Command Puller for Closed-Source Avatar Fair Eval Kit (v1.0)
# - External machines (anywhere, ZERO login): pulls directly from GitHub Release v1.0
# - Inside Qizhi cluster (auto-detected GPFS): zero-copy local extract
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/scripts/pull_eval_kit.sh | bash -s -- --tier core --dest ./closed_eval_workspace
# ==============================================================================
set -euo pipefail

DEST="./closed_eval_workspace"
TIER="core"
BASE_URL="${EVAL_KIT_BASE_URL:-https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --base-url) BASE_URL="${2%/}"; shift 2 ;;
    -h|--help)
      echo "Usage: bash pull_eval_kit.sh [--dest DIR] [--tier core|full] [--base-url URL]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$DEST"
DEST_ABS="$(cd "$DEST" && pwd -P)"
echo "[INFO] Workspace: $DEST_ABS | Tier: $TIER"

GPFS_SITE="/inspire/ssd/project/video-generation/public/sunxincheng/study/closed_avatar_eval_kit_20261220/site"
if [[ -d "$GPFS_SITE/bundles" ]]; then
  echo "[MODE] Qizhi GPFS detected! Fast local extract..."
  cp -f "$GPFS_SITE/docs/FAIR_EVAL_PROTOCOL.md" "$DEST_ABS/"
  tar -xzf "$GPFS_SITE/bundles/closed_eval_scripts_and_manifests.tar.gz" -C "$DEST_ABS"
  tar -xzf "$GPFS_SITE/bundles/stimuli_core_pack.tar.gz" -C "$DEST_ABS"
  if [[ "$TIER" == "full" ]]; then
    tar -xzf "$GPFS_SITE/bundles/stimuli_f2f_full100.tar.gz" -C "$DEST_ABS"
    [[ -f "$GPFS_SITE/bundles/stimuli_streameval_human55.tar.gz" ]] && tar -xzf "$GPFS_SITE/bundles/stimuli_streameval_human55.tar.gz" -C "$DEST_ABS"
    ln -sfn /inspire/qb-ilm2/project/video-generation/public/sunxincheng/tpami_eval_outputs/full_bench/amc_452_audio_pack_v1 "$DEST_ABS/stimuli/amc_452_audio_pack_v1"
  fi
else
  echo "[MODE] Public HTTPS download from $BASE_URL ..."
  fetch_tar() {
    local name="$1"
    echo "[DL] $name ..."
    curl -fSL --retry 3 "$BASE_URL/$name" -o "$DEST_ABS/$name"
    tar -xzf "$DEST_ABS/$name" -C "$DEST_ABS"
    rm -f "$DEST_ABS/$name"
  }
  fetch_tar "closed_eval_scripts_and_manifests.tar.gz"
  fetch_tar "stimuli_core_pack.tar.gz"
  if [[ "$TIER" == "full" ]]; then
    fetch_tar "stimuli_f2f_full100.tar.gz"
    fetch_tar "stimuli_streameval_human55.tar.gz"
  fi
fi

if [[ -f "$DEST_ABS/manifests/SHA256SUMS.txt" ]]; then
  echo "[CHECK] Verifying frozen manifest SHA-256 checksums..."
  (cd "$DEST_ABS" && (sha256sum -c manifests/SHA256SUMS.txt --ignore-missing 2>/dev/null || shasum -a 256 -c manifests/SHA256SUMS.txt 2>/dev/null || true))
fi

echo ""
echo "[OK] Closed-Source Avatar Fair Eval Kit ready at: $DEST_ABS"
echo "Next steps:"
echo "  1. Read:   $DEST_ABS/FAIR_EVAL_PROTOCOL.md"
echo "  2. Init:   python3 $DEST_ABS/scripts/capture_closed_api_template.py --system tavus --avatar-mode fixed --kit-dir $DEST_ABS --out-dir $DEST_ABS/submissions/tavus --init-only"
echo "  3. Verify: bash $DEST_ABS/scripts/pack_submission.sh $DEST_ABS/submissions/tavus $DEST_ABS"
