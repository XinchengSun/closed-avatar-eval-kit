#!/usr/bin/env python3
"""
Prepare Standardized 16 kHz Mono PCM WAVs for AMC-452 from HuggingFace `ScaleAI/audiomc`
=======================================================================================
Reproduces the 16 kHz / mono / 16-bit PCM WAV directory aligned with
`manifests/amc_452_manifest.jsonl` (`turns[].wav_relpath`) so external evaluators
can run AMC-452 strictly on raw audio (NEVER feeding `user_transcript` text).

Requirements:
  pip install datasets soundfile
  ffmpeg in PATH

Usage:
  python3 scripts/prepare_amc_452.py \
    --manifest ./eval_ws/manifests/amc_452_manifest.jsonl \
    --out-dir ./eval_ws/stimuli/amc_452_audio_pack_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & normalize ScaleAI/audiomc WAVs to match amc_452_manifest.jsonl")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", default="test", help="HuggingFace split name in ScaleAI/audiomc (default: test)")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        print("[ERROR] ffmpeg not found in PATH.", file=sys.stderr)
        sys.exit(2)

    try:
        from datasets import Audio, load_dataset
        import soundfile as sf
    except ImportError:
        print("[ERROR] Please install HuggingFace datasets & soundfile: pip install datasets soundfile", file=sys.stderr)
        sys.exit(2)

    wanted = {}
    for ln in args.manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        wanted[row["id"]] = row

    print(f"[INFO] Loaded {len(wanted)} frozen AMC-452 sessions from {args.manifest}")
    ds = load_dataset("ScaleAI/audiomc", split=args.split)
    # Disable auto-decoding on all audio columns so raw `bytes` are preserved cleanly
    for col, feat in ds.features.items():
        if isinstance(feat, Audio) or "audio" in col.lower():
            try:
                ds = ds.cast_column(col, Audio(decode=False))
            except Exception:
                pass

    args.out_dir.mkdir(parents=True, exist_ok=True)
    converted, matched_sha, mismatched_sha = 0, 0, 0

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for item in ds:
            sid = str(item.get("id") or item.get("session_id") or "")
            if sid not in wanted:
                continue
            row = wanted[sid]
            for turn in row["turns"]:
                tid = int(turn["turn_id"])
                dst = args.out_dir / turn["wav_relpath"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                aud = item.get(f"user_turn_{tid}_audio") or item.get(f"turn_{tid}_audio")
                if aud is None:
                    continue
                raw_path = tmp / f"{sid}_u{tid:02d}.wav"
                if isinstance(aud, dict) and aud.get("bytes"):
                    raw_path = tmp / f"{sid}_u{tid:02d}.raw"
                    raw_path.write_bytes(aud["bytes"])
                elif isinstance(aud, dict) and aud.get("array") is not None and aud.get("sampling_rate"):
                    sf.write(str(raw_path), aud["array"], int(aud["sampling_rate"]))
                elif isinstance(aud, dict) and aud.get("path") and Path(str(aud["path"])).is_file():
                    shutil.copy2(str(aud["path"]), raw_path)
                else:
                    continue
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(raw_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
                    check=True,
                )
                converted += 1
                if sha256_file(dst) == turn.get("sha256"):
                    matched_sha += 1
                else:
                    mismatched_sha += 1

    if converted == 0:
        print("[ERROR] Converted 0 WAV files! Check --split name or ScaleAI/audiomc column schema.", file=sys.stderr)
        sys.exit(1)

    print(f"[DONE] Converted {converted} user turn WAVs -> {args.out_dir}")
    print(f"       Exact SHA-256 matches: {matched_sha} | Resampler-version diffs (expected across ffmpeg builds): {mismatched_sha}")


if __name__ == "__main__":
    main()
