#!/usr/bin/env bash
# ==============================================================================
# One-Command Puller for Fair Avatar Evaluation Kit (v1.1)
# - Pulls frozen stimuli bundles from GitHub Release v1.0 (or Qizhi GPFS zero-copy)
# - ALWAYS overlays latest v1.1 docs/ & scripts/ from GitHub main (FAILS LOUDLY on error!)
# - Strictly verifies frozen manifest SHA-256 checksums (NO silent swallow!)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/scripts/pull_eval_kit.sh | bash -s -- --tier core --dest ./eval_ws
#   curl -fsSL https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/scripts/pull_eval_kit.sh | bash -s -- --tier full --dest ./eval_ws
# ==============================================================================
set -euo pipefail

DEST="./eval_ws"
TIER="core"
BASE_URL="${EVAL_KIT_BASE_URL:-https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0}"
RAW_MAIN="${EVAL_KIT_RAW_MAIN:-https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main}"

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

mkdir -p "$DEST/docs" "$DEST/scripts"
DEST_ABS="$(cd "$DEST" && pwd -P)"
echo "[INFO] Workspace: $DEST_ABS | Tier: $TIER"

GPFS_SITE="/inspire/ssd/project/video-generation/public/sunxincheng/study/closed_avatar_eval_kit_20261220/site"
if [[ -d "$GPFS_SITE/bundles" ]]; then
  echo "[MODE] Qizhi GPFS detected! Fast local extract..."
  tar -xzf "$GPFS_SITE/bundles/closed_eval_scripts_and_manifests.tar.gz" -C "$DEST_ABS"
  tar -xzf "$GPFS_SITE/bundles/stimuli_core_pack.tar.gz" -C "$DEST_ABS"
  if [[ "$TIER" == "full" ]]; then
    tar -xzf "$GPFS_SITE/bundles/stimuli_f2f_full100.tar.gz" -C "$DEST_ABS"
    [[ -f "$GPFS_SITE/bundles/stimuli_streameval_human55.tar.gz" ]] && tar -xzf "$GPFS_SITE/bundles/stimuli_streameval_human55.tar.gz" -C "$DEST_ABS"
    ln -sfn /inspire/qb-ilm2/project/video-generation/public/sunxincheng/tpami_eval_outputs/full_bench/amc_452_audio_pack_v1 "$DEST_ABS/stimuli/amc_452_audio_pack_v1"
  fi
  for f in README.md FAIR_EVAL_PROTOCOL.md; do
    [[ -f "$GPFS_SITE/$f" ]] && cp -f "$GPFS_SITE/$f" "$DEST_ABS/$f"
  done
  [[ -d "$GPFS_SITE/docs" ]] && cp -rf "$GPFS_SITE/docs/"* "$DEST_ABS/docs/"
  [[ -d "$GPFS_SITE/scripts" ]] && cp -rf "$GPFS_SITE/scripts/"* "$DEST_ABS/scripts/"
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
  echo "[SYNC] Overlaying real portrait PNGs (replacing any legacy v1.0 symlinks)..."
  mkdir -p "$DEST_ABS/stimuli/portraits/five_faces"
  for prel in \
    stimuli/portraits/portrait_main.png \
    stimuli/portraits/five_faces/p1.png \
    stimuli/portraits/five_faces/p2.png \
    stimuli/portraits/five_faces/p3.png \
    stimuli/portraits/five_faces/p4.png \
    stimuli/portraits/five_faces/p5.png; do
    rm -f "$DEST_ABS/$prel"
    curl -fsSL --retry 3 "$RAW_MAIN/$prel" -o "$DEST_ABS/$prel"
  done
  echo "[SYNC] Overlaying latest v1.1 docs & scripts from main (strict mode)..."
  for rel in \
    README.md \
    FAIR_EVAL_PROTOCOL.md \
    docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md \
    docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md \
    docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md \
    docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md \
    scripts/capture_closed_api_template.py \
    scripts/verify_submission.py \
    scripts/score_closed_submission.py \
    scripts/pack_submission.sh \
    scripts/adaptive_mic_leveler.py \
    scripts/prepare_amc_452.py; do
    curl -fsSL --retry 3 "$RAW_MAIN/$rel" -o "$DEST_ABS/$rel"
  done
  chmod +x "$DEST_ABS/scripts/"*.sh
fi

echo "[CHECK] Verifying frozen manifest SHA-256 checksums (strict)..."
(
  cd "$DEST_ABS"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c manifests/SHA256SUMS.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c manifests/SHA256SUMS.txt
  else
    echo "[ERROR] Neither sha256sum nor shasum found to verify frozen manifests." >&2
    exit 1
  fi
)

echo ""
echo "[OK] Fair Avatar Evaluation Kit (v1.1) ready at: $DEST_ABS"
echo "Read first:"
echo "  1. $DEST_ABS/docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md   (3 tables column-by-column spec & eligibility)"
echo "  2. $DEST_ABS/docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md (AptAvatar 14B / TaoMate-R1 / Vidu S3 Pro lossless deploy)"
echo "  3. $DEST_ABS/docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md  (5 commercial APIs + realistic budgets)"
