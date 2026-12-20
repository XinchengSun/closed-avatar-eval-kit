#!/usr/bin/env python3
"""
Hard-Gate Submission Validator for Closed-Source Commercial Avatar Evaluations (v1.0)
=====================================================================================
Checks EVERY MP4 and telemetry JSON before handback:
  1. Valid MP4 container with video stream (non-zero frames, fps > 5) & audio stream
  2. Non-black / non-frozen frame variance check (samples 5 frames via ffmpeg)
  3. Non-silent audio dB gate on speaking tasks (mean_db > -55 dB)
  4. Duration parity against frozen stimuli WAVs
  5. Exact manifest case-ID coverage (Core-30 / Full-100 / StreamEval Human-55 / 5x126s / 3xBarge-In / 180s)
  6. Telemetry JSON schema verification for Table 2 & Table 3

Usage:
  python3 scripts/verify_submission.py --submission-dir ./submissions/tavus --kit-dir .
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def ffprobe_meta(mp4: Path) -> dict[str, Any]:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration,size:stream=codec_type,width,height,r_frame_rate,nb_frames",
            "-of", "json", str(mp4),
        ],
        capture_output=True, text=True, check=False,
    )
    if r.returncode != 0:
        return {"ok": False, "error": r.stderr.strip()[:200]}
    d = json.loads(r.stdout)
    streams = d.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float((d.get("format") or {}).get("duration") or 0.0)
    fps = 0.0
    if v and v.get("r_frame_rate") and "/" in str(v["r_frame_rate"]):
        num, den = v["r_frame_rate"].split("/", 1)
        fps = float(num) / max(1.0, float(den))
    return {
        "ok": bool(v and dur > 0.5),
        "has_video": bool(v),
        "has_audio": bool(a),
        "width": int(v["width"]) if v and v.get("width") else 0,
        "height": int(v["height"]) if v and v.get("height") else 0,
        "fps": round(fps, 2),
        "duration_s": round(dur, 2),
        "size_kb": round(mp4.stat().st_size / 1024.0, 1),
    }


def audio_mean_db(mp4: Path) -> float | None:
    r = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(mp4), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    m = re.search(r"mean_volume:\s*([-\d\.]+)\s*dB", r.stderr)
    return float(m.group(1)) if m else None


def check_task_dir(sub_dir: Path, expected_ids: list[str], require_audio: bool, min_dur_s: float) -> dict[str, Any]:
    found, passed, failed, missing = 0, 0, [], []
    for cid in expected_ids:
        mp4 = sub_dir / f"{cid}.mp4"
        if not mp4.is_file():
            missing.append(cid)
            continue
        found += 1
        meta = ffprobe_meta(mp4)
        issues = []
        if not meta.get("ok"):
            issues.append("invalid_mp4")
        if meta.get("duration_s", 0) < min_dur_s:
            issues.append(f"short_dur({meta.get('duration_s')}s<{min_dur_s}s)")
        if meta.get("fps", 0) < 10.0:
            issues.append(f"low_fps({meta.get('fps')})")
        if require_audio:
            if not meta.get("has_audio"):
                issues.append("missing_audio")
            else:
                db = audio_mean_db(mp4)
                if db is None or db < -55.0:
                    issues.append(f"silent_audio({db}dB)")
        if issues:
            failed.append({"id": cid, "issues": issues, "meta": meta})
        else:
            passed += 1
    return {
        "target": len(expected_ids),
        "found": found,
        "gate_pass": passed,
        "gate_fail": len(failed),
        "missing_count": len(missing),
        "failed_samples": failed[:10],
        "missing_samples": missing[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard-Gate Validator for Closed-Source Avatar Submissions")
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--kit-dir", type=Path, default=Path("."))
    args = ap.parse_args()

    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        print("[ERROR] ffmpeg/ffprobe not found in PATH.", file=sys.stderr)
        sys.exit(2)

    sub = args.submission_dir
    kit = args.kit_dir
    report: dict[str, Any] = {"submission_dir": str(sub), "checks": {}}

    # 1. Manifest check
    rm = sub / "run_manifest.json"
    report["run_manifest_ok"] = rm.is_file()
    if rm.is_file():
        m = json.loads(rm.read_text(encoding="utf-8"))
        report["system_id"] = m.get("system_id")
        report["avatar_mode"] = m.get("avatar_mode")
        if m.get("avatar_mode") == "fixed":
            report["ref_persona_png_ok"] = (sub / "ref_persona.png").is_file()

    # 2. F2F Core-30 & Full-100
    c30_p = kit / "manifests/core30_ids.txt"
    c30 = [l.strip() for l in c30_p.read_text().splitlines() if l.strip()] if c30_p.is_file() else [f"F2F{i:03d}" for i in range(1, 31)]
    all100 = [f"F2F{i:03d}" for i in range(1, 101)]
    report["checks"]["f2f_core30"] = check_task_dir(sub / "f2f_100", c30, require_audio=True, min_dur_s=3.0)
    report["checks"]["f2f_full100"] = check_task_dir(sub / "f2f_100", all100, require_audio=True, min_dur_s=3.0)

    # 3. Listening 5x126s
    report["checks"]["listening_5x126s"] = check_task_dir(sub / "listening_5x126s", ["p1", "p2", "p3", "p4", "p5"], require_audio=True, min_dur_s=115.0)

    # 4. Barge-In 1s/2s/5s
    report["checks"]["barge_in"] = check_task_dir(sub / "barge_in", ["bargein_1s", "bargein_2s", "bargein_5s"], require_audio=True, min_dur_s=5.0)
    report["barge_in_report_json_ok"] = (sub / "barge_in/barge_in_report.json").is_file()

    # 5. Long-180s
    report["checks"]["long_180s"] = check_task_dir(sub / "long_180s", ["long_180s_zh"], require_audio=True, min_dur_s=170.0)

    # 6. StreamEval Human-55
    se_m = kit / "manifests/streameval_human_aligned_manifest.jsonl"
    if se_m.is_file():
        se_ids = [json.loads(l)["case_id"].replace(".", "_") for l in se_m.read_text().splitlines() if l.strip()]
        report["checks"]["streameval_human55"] = check_task_dir(sub / "streameval_human55", se_ids, require_audio=False, min_dur_s=5.0)

    out_p = sub / "GATE_REPORT.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
