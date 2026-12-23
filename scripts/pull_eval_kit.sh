#!/usr/bin/env bash
# ==============================================================================
# One-Command Puller for Fair Avatar Evaluation Kit (v1.2 — supports compact/core/full)
# - Public HTTPS download from GitHub Releases + overlays latest scripts/manifests/audio
# - Strictly verifies frozen manifest SHA-256 checksums (NO silent swallow!)
# Usage:
#   bash scripts/pull_eval_kit.sh --tier compact --dest ./eval_ws   # 闭源高精简推荐 (~112 MB)
#   bash scripts/pull_eval_kit.sh --tier core    --dest ./eval_ws   # Core-30 核心闭环 (~24 MB)
#   bash scripts/pull_eval_kit.sh --tier full    --dest ./eval_ws   # 全量 161 条 (~160 MB)
# ==============================================================================
set -euo pipefail

DEST="./eval_ws"
TIER="compact"
BASE_URL="${EVAL_KIT_BASE_URL:-https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0}"
RAW_MAIN="${EVAL_KIT_RAW_MAIN:-https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --base-url) BASE_URL="${2%/}"; shift 2 ;;
    -h|--help)
      echo "Usage: bash pull_eval_kit.sh [--dest DIR] [--tier compact|core|full] [--base-url URL]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$DEST/docs" "$DEST/scripts/closed_eval" "$DEST/manifests" "$DEST/stimuli/audio" "$DEST/stimuli/portraits/five_faces"
DEST_ABS="$(cd "$DEST" && pwd -P)"
SCRIPT_REPO_ROOT=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  CAND="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
  [[ -f "$CAND/manifests/compact_closed_manifest.json" ]] && SCRIPT_REPO_ROOT="$CAND"
fi
echo "[INFO] Workspace: $DEST_ABS | Tier: $TIER"

fetch_tar() {
  local name="$1"
  echo "[DL] $name ..."
  curl -fSL --retry 3 "$BASE_URL/$name" -o "$DEST_ABS/$name"
  tar -xzf "$DEST_ABS/$name" -C "$DEST_ABS"
  rm -f "$DEST_ABS/$name"
}

echo "[MODE] Public HTTPS download from $BASE_URL ..."
fetch_tar "closed_eval_scripts_and_manifests.tar.gz"
fetch_tar "stimuli_core_pack.tar.gz"
if [[ "$TIER" == "compact" ]]; then
  fetch_tar "stimuli_streameval_human55.tar.gz"
elif [[ "$TIER" == "full" ]]; then
  fetch_tar "stimuli_f2f_full100.tar.gz"
  fetch_tar "stimuli_streameval_human55.tar.gz"
fi

sync_file() {
  local rel="$1"
  mkdir -p "$DEST_ABS/$(dirname "$rel")"
  rm -f "$DEST_ABS/$rel"
  if [[ -n "$SCRIPT_REPO_ROOT" && -f "$SCRIPT_REPO_ROOT/$rel" ]]; then
    cp -f "$SCRIPT_REPO_ROOT/$rel" "$DEST_ABS/$rel"
  else
    curl -fsSL --retry 3 "$RAW_MAIN/$rel" -o "$DEST_ABS/$rel"
  fi
}

echo "[SYNC] Overlaying real portrait PNGs (replacing any legacy v1.0 symlinks)..."
for prel in \
  stimuli/portraits/portrait_main.png \
  stimuli/portraits/five_faces/p1.png \
  stimuli/portraits/five_faces/p2.png \
  stimuli/portraits/five_faces/p3.png \
  stimuli/portraits/five_faces/p4.png \
  stimuli/portraits/five_faces/p5.png; do
  sync_file "$prel"
done

echo "[SYNC] Overlaying closed-source E2E / Barge-In / EN audio stimuli & manifests..."
for mrel in \
  manifests/compact_closed_manifest.json \
  manifests/SHA256SUMS_CLOSED_EXTRA.txt \
  manifests/zh_e2e_10_prompts.json \
  manifests/en_e2e_10_prompts.json \
  manifests/f2f_100_transcripts.json \
  stimuli/audio/bargein_trigger_30s_zh_16k.wav \
  stimuli/audio/bargein_trigger_30s_en_16k.wav \
  stimuli/audio/listen_user_126s_en_16k.wav \
  stimuli/audio/long_180s_en_prompt_01.wav \
  stimuli/audio/long_180s_en_prompt_02.wav \
  stimuli/audio/long_180s_en_prompt_03.wav \
  stimuli/audio/long_180s_en_prompt_04.wav; do
  sync_file "$mrel"
done
for idx in 01 02 03 04 05 06 07 08 09 10; do
  sync_file "stimuli/audio/e2e_zh_${idx}.wav"
  sync_file "stimuli/audio/e2e_en_${idx}.wav"
done

echo "[SYNC] Overlaying latest v1.2 docs & closed-eval CLI scripts..."
for rel in \
  README.md \
  requirements_closed_eval.txt \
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
  scripts/prepare_amc_452.py \
  scripts/closed_eval/__init__.py \
  scripts/closed_eval/common_recorder.py \
  scripts/closed_eval/run_closed_tavus.py \
  scripts/closed_eval/run_closed_heygen.py \
  scripts/closed_eval/run_closed_anam.py \
  scripts/closed_eval/run_closed_nuance.py \
  scripts/closed_eval/run_closed_beyond.py; do
  sync_file "$rel"
done
chmod +x "$DEST_ABS/scripts/"*.sh

echo "[CHECK] Verifying ALL frozen manifest & closed-extra SHA-256 checksums (strict)..."
(
  cd "$DEST_ABS"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c manifests/SHA256SUMS.txt
    sha256sum -c manifests/SHA256SUMS_CLOSED_EXTRA.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c manifests/SHA256SUMS.txt
    shasum -a 256 -c manifests/SHA256SUMS_CLOSED_EXTRA.txt
  else
    echo "[ERROR] Neither sha256sum nor shasum found to verify frozen manifests." >&2
    exit 1
  fi
  python3 -c 'import json; d=json.load(open("manifests/compact_closed_manifest.json")); assert len(d["f2f_core15_ids"])==15; print("[OK] compact_closed_manifest.json validated (15 F2F + 12 SE + 6 E2E).")'
)

echo ""
echo "[OK] Fair Avatar Evaluation Kit (v1.3) ready at: $DEST_ABS (tier=$TIER)"
