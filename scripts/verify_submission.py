#!/usr/bin/env python3
"""
Hard-Gate Submission Validator for Closed-Source & Rescued Heavy Open-Source Avatar Evaluations (v1.2)
======================================================================================================
Strict zero-false-pass / zero-false-fail validator before handback:
  1. Valid MP4 container with video stream (fps >= 10) & required audio stream (non-silent > -55 dB)
  2. Start / Mid / End (10% / 50% / 85%) non-black & non-frozen visual check via ffmpeg signalstats
     (black_video = hard fail everywhere; frozen_video = warning only on pure-silence Idle listening)
  3. Per-case duration parity against frozen manifests:
     - F2F Core-30 / Full-100: requires manifests/core30_ids.txt (NO silent fallback!); skipped for closed_e2e_only (Nuance)
     - StreamEval Human-55: checks EACH case against max(0.8s, 0.85 * audio_total_s) and enforces
       require_audio=True on all 25 avatar_performance (speaking) cases; skipped for closed_e2e_only (Nuance)
     - Listening 5x126s: min_dur_s = 120.0 (guarantees [102-116s] VLM & [104-110s] Blind windows)
     - Long-180s: min_dur_s = 170.0 (long_180s_zh.mp4 or long_180s_en.mp4 for en_only_platform) + telemetry_180s.json
  4. Scope- & Tier-aware missing-file gate (--eval-scope closed_full|closed_modular|closed_e2e_only|open_heavy_lossless)
     respecting declared run_manifest.json["failed_cases"] so empty submissions NEVER false-pass
  5. Strict run_manifest.json check rejecting FILL_ME / template pipe placeholders & degradation flags;
     validates ref_persona.png when avatar_mode == "fixed"
  6. Schema checks on barge_in_report.json, telemetry_180s.json, e2e_conv_log.jsonl, amc_452/predictions.jsonl

Usage:
  python3 scripts/verify_submission.py --submission-dir ./submissions/anam --kit-dir ./eval_ws --eval-scope closed_full --tier core
  python3 scripts/verify_submission.py --submission-dir ./submissions/beyond --kit-dir ./eval_ws --eval-scope closed_modular --tier full
  python3 scripts/verify_submission.py --submission-dir ./submissions/nuance --kit-dir ./eval_ws --eval-scope closed_e2e_only --tier full
  python3 scripts/verify_submission.py --submission-dir ./submissions/aptavatar_14b --kit-dir ./eval_ws --eval-scope open_heavy_lossless --tier core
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

PLACEHOLDER_TOKENS = ("FILL_ME", "REQUIRED_FOR_MODULAR_API", "native_s2s | cascaded", "none | v1_hop_rms", "official_bf16 | official_w4a8")


def ffprobe_meta(mp4: Path) -> dict[str, Any]:
    if shutil.which("ffprobe"):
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

    # Graceful fallback when only ffmpeg (no ffprobe binary) is on PATH
    r = subprocess.run(["ffmpeg", "-i", str(mp4)], capture_output=True, text=True, check=False)
    err = r.stderr or ""
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):([\d\.]+)", err)
    dur = (
        int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        if m_dur
        else 0.0
    )
    m_v = re.search(r"Stream #[^\n]*Video:[^\n]*?(\d{2,5})x(\d{2,5})[^\n]*?([\d\.]+)\s*fps", err)
    has_audio = bool(re.search(r"Stream #[^\n]*Audio:", err))
    if not m_v:
        return {"ok": False, "error": err[-200:].strip()}
    return {
        "ok": dur > 0.5,
        "has_video": True,
        "has_audio": has_audio,
        "width": int(m_v.group(1)),
        "height": int(m_v.group(2)),
        "fps": round(float(m_v.group(3)), 2),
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


def check_visual_start_mid_end(mp4: Path, dur_s: float, allow_idle_frozen: bool = False) -> tuple[list[str], list[str]]:
    """Sample 3 windows (10%, 50%, 85% of clip) via ffmpeg signalstats. Returns (hard_issues, warnings)."""
    hard_issues: list[str] = []
    warnings: list[str] = []
    if dur_s <= 0.8:
        return hard_issues, warnings

    fracs = [0.10, 0.50, 0.85] if dur_s >= 6.0 else [0.20]
    all_yavg: list[float] = []
    all_ydif: list[float] = []
    for f in fracs:
        ss = max(0.0, dur_s * f)
        win = min(2.0, max(0.5, dur_s - ss))
        r = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-ss", f"{ss:.2f}", "-t", f"{win:.2f}",
                "-i", str(mp4), "-vf", "fps=2,signalstats,metadata=print:file=-", "-f", "null", "-",
            ],
            capture_output=True, text=True, check=False,
        )
        yavgs = [float(x) for x in re.findall(r"lavfi\.signalstats\.YAVG=([0-9\.]+)", r.stdout)]
        ydifs = [float(x) for x in re.findall(r"lavfi\.signalstats\.YDIF=([0-9\.]+)", r.stdout)]
        if yavgs:
            all_yavg.extend(yavgs)
            if max(yavgs) < 8.0:
                hard_issues.append(f"black_segment@{int(f*100)}%(max_YAVG={max(yavgs):.1f})")
        if len(ydifs) >= 2:
            all_ydif.extend(ydifs[1:])

    if all_ydif and max(all_ydif) < 0.05:
        msg = f"frozen_video(max_YDIF={max(all_ydif):.4f})"
        if allow_idle_frozen:
            warnings.append(msg)
        else:
            hard_issues.append(msg)
    return hard_issues, warnings


def check_cases(
    sub_dir: Path,
    case_specs: list[dict[str, Any]],
    declared_failed: set[str],
    check_visual: bool = True,
) -> dict[str, Any]:
    found, passed = 0, 0
    failed, missing, warnings_list = [], [], []
    declared_failed_hits = []

    for spec in case_specs:
        cid = spec["id"]
        req_audio = bool(spec["require_audio"])
        min_dur = float(spec["min_dur_s"])
        allow_idle_frozen = bool(spec.get("allow_idle_frozen", False))
        mp4 = sub_dir / f"{cid}.mp4"
        if not mp4.is_file():
            if cid in declared_failed:
                declared_failed_hits.append(cid)
            else:
                missing.append(cid)
            continue
        found += 1
        meta = ffprobe_meta(mp4)
        issues: list[str] = []
        warns: list[str] = []
        if not meta.get("ok"):
            issues.append("invalid_mp4")
        if meta.get("duration_s", 0.0) < min_dur:
            issues.append(f"short_dur({meta.get('duration_s')}s<{min_dur:.2f}s)")
        if meta.get("fps", 0.0) < 10.0:
            issues.append(f"low_fps({meta.get('fps')})")
        if req_audio:
            if not meta.get("has_audio"):
                issues.append("missing_audio")
            else:
                db = audio_mean_db(mp4)
                if db is None or db < -55.0:
                    issues.append(f"silent_audio({db}dB)")
        if check_visual and meta.get("ok"):
            vh, vw = check_visual_start_mid_end(mp4, meta.get("duration_s", 0.0), allow_idle_frozen=allow_idle_frozen)
            issues.extend(vh)
            warns.extend(vw)
        if warns:
            warnings_list.append({"id": cid, "warnings": warns})
        if issues:
            failed.append({"id": cid, "issues": issues, "meta": meta})
        else:
            passed += 1

    return {
        "target": len(case_specs),
        "found": found,
        "gate_pass": passed,
        "gate_fail": len(failed),
        "declared_failed_count": len(declared_failed_hits),
        "undeclared_missing_count": len(missing),
        "warnings_count": len(warnings_list),
        "failed_samples": failed[:10],
        "missing_samples": missing[:10],
        "warning_samples": warnings_list[:5],
    }


def _has_placeholder(val: Any) -> bool:
    if isinstance(val, str):
        return (" | " in val) or any(tok in val for tok in PLACEHOLDER_TOKENS)
    return False


def validate_manifest(rm_path: Path) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    if not rm_path.is_file():
        return {}, ["missing_run_manifest_json"]
    try:
        m = json.loads(rm_path.read_text(encoding="utf-8"))
    except Exception as e:
        return {}, [f"invalid_json_run_manifest({e})"]

    if not m.get("fair_eval_rules_acked"):
        issues.append("fair_eval_rules_not_acked")
    for k in (
        "system_id", "avatar_mode", "streameval_portrait_mode", "language_mode",
        "execution_mode", "sdk_or_api_version", "frontend_profile", "audio_leveling_frontend",
    ):
        if not m.get(k) or _has_placeholder(m.get(k)):
            issues.append(f"unfilled_or_placeholder:{k}")

    lra = m.get("lossless_reproduction_attestation")
    if not isinstance(lra, dict):
        issues.append("missing_lossless_reproduction_attestation")
    else:
        if lra.get("non_official_degradation") is not False:
            issues.append("non_official_degradation_must_be_false")
        for k in ("repo_url_and_commit_sha", "checkpoint_variant", "resolution_native", "denoising_steps_official", "table2_native_vram_note"):
            if lra.get(k) is None or _has_placeholder(lra.get(k)):
                issues.append(f"unfilled_or_placeholder:lossless_reproduction_attestation.{k}")

    if m.get("system_id") == "beyond" and m.get("frontend_profile") not in ("renderer_only_s2v", "native_s2s", "cascaded"):
        issues.append("beyond_frontend_profile_must_be_renderer_only_s2v_or_native_s2s_or_cascaded")
    return m, issues


def validate_bargein_report(path: Path) -> tuple[bool, list[str]]:
    if not path.is_file():
        return False, ["missing_barge_in_report_json"]
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"invalid_barge_in_report_json({e})"]
    issues = []
    trials = d.get("trials")
    if not isinstance(trials, list) or len(trials) < 3:
        issues.append("barge_in_report_needs_3_trials_list")
    else:
        for i, t in enumerate(trials):
            for req in ("bargein_delay_s", "stop_lat_ms", "resp_lat_s", "graceful", "echo_self_trigger_count"):
                if req not in t:
                    issues.append(f"trial[{i}]_missing_{req}")
            if not isinstance(t.get("graceful"), bool):
                issues.append(f"trial[{i}]_graceful_must_be_bool")
            if t.get("graceful") is True and t.get("stop_lat_ms") is None:
                issues.append(f"trial[{i}]_graceful_true_requires_numeric_stop_lat_ms")
    return len(issues) == 0, issues


def validate_long180_telemetry(path: Path, min_span_s: float = 170.0) -> tuple[bool, list[str]]:
    if not path.is_file():
        return False, ["missing_telemetry_180s_json"]
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"invalid_telemetry_180s_json({e})"]
    issues = []
    pts = d.get("frame_pts_ms")
    if not isinstance(pts, list) or len(pts) < 100:
        issues.append("telemetry_180s_missing_frame_pts_ms_list")
    else:
        span_s = (float(pts[-1]) - float(pts[0])) / 1000.0
        req_span = max(30.0, min_span_s - 5.0)
        if span_s < req_span:
            issues.append(f"telemetry_180s_short_pts_span({span_s:.1f}s<{req_span:.1f}s)")
    return len(issues) == 0, issues


def validate_e2e_conv(
    sub: Path,
    declared_failed: set[str],
    check_visual: bool,
    expected_turns: int | None = None,
    allow_partial: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate e2e_conv/e2e_conv_log.jsonl & corresponding MP4s for closed_full / closed_e2e_only."""
    e2e_dir = sub / "e2e_conv"
    log_p = e2e_dir / "e2e_conv_log.jsonl"
    issues: list[str] = []
    if not log_p.is_file():
        return {"present": False}, ["missing_e2e_conv_log_jsonl"]
    rows = []
    seen_ids: set[str] = set()
    for i, ln in enumerate(log_p.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception as e:
            issues.append(f"e2e_conv_log_line_{i}_invalid_json({e})")
            continue
        for req in ("case_id", "assistant_text", "interrupted", "t_utterance_end_ms", "t_first_audio_ms"):
            if req not in r:
                issues.append(f"e2e_conv_log_line_{i}_missing_{req}")
        cid = str(r.get("case_id") or "")
        if cid in seen_ids:
            issues.append(f"e2e_conv_log_duplicate_case_id:{cid}")
        if cid:
            seen_ids.add(cid)
        rows.append(r)
    if not rows:
        issues.append("e2e_conv_log_jsonl_empty")
        return {"present": True, "rows": 0}, issues
    if expected_turns is not None and not allow_partial:
        covered = len(seen_ids) + sum(1 for cid in declared_failed if cid.startswith("e2e_"))
        if covered < expected_turns:
            issues.append(f"e2e_conv_insufficient_turns({covered}<{expected_turns})")
    non_empty_txt = sum(1 for r in rows if str(r.get("assistant_text") or "").strip())
    specs = [
        {"id": str(r["case_id"]), "require_audio": True, "min_dur_s": 2.0, "allow_idle_frozen": False}
        for r in rows if r.get("case_id")
    ]
    res = check_cases(e2e_dir, specs, declared_failed, check_visual=check_visual)
    res["log_rows"] = len(rows)
    res["non_empty_assistant_text_rows"] = non_empty_txt
    if non_empty_txt == 0:
        res["warning"] = "all_assistant_text_empty_check_transcript_capture"
    return res, issues


def validate_amc_predictions(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False, "valid": True, "note": "Tier-2 optional unless --require-amc"}
    n, bad_mode = 0, 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        n += 1
        row = json.loads(ln)
        if row.get("input_mode") != "raw_audio_only":
            bad_mode += 1
    return {"present": True, "rows": n, "bad_input_mode_rows": bad_mode, "valid": (n > 0 and bad_mode == 0)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard-Gate Validator for Fair Avatar Submissions (v1.2)")
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--kit-dir", type=Path, default=Path("."))
    ap.add_argument(
        "--eval-scope",
        choices=["auto", "closed_full", "closed_modular", "closed_e2e_only", "open_heavy_lossless"],
        default="auto",
    )
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="core", help="compact=Core-15+SE-12+1-2x126s+180s; core=Core-30+5x126s+180s; full=F2F-100+SE-55+5x126s+180s")
    ap.add_argument("--allow-partial", action="store_true", help="Report missing files without failing exit code (for mid-run QC only; NEVER use for final pack)")
    ap.add_argument("--skip-visual-check", action="store_true", help="Skip ffmpeg signalstats black/frozen check")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        print("[ERROR] ffmpeg not found in PATH.", file=sys.stderr)
        sys.exit(2)

    sub = args.submission_dir
    kit = args.kit_dir
    rm = sub / "run_manifest.json"
    m, manifest_issues = validate_manifest(rm)

    scope = args.eval_scope
    if scope == "auto":
        if m.get("eval_scope"):
            scope = m["eval_scope"]
        elif m.get("system_id") in {"aptavatar_14b", "taomate_r1", "vidu_s3_pro", "custom_open"}:
            scope = "open_heavy_lossless"
        elif m.get("system_id") == "beyond":
            scope = "closed_modular"
        elif m.get("system_id") == "nuance":
            scope = "closed_e2e_only"
        else:
            scope = "closed_full"

    declared_failed = set(str(x) for x in (m.get("failed_cases") or []))
    is_open_heavy = scope == "open_heavy_lossless"
    is_closed_modular = scope == "closed_modular"
    is_closed_e2e_only = scope == "closed_e2e_only"
    is_s2v_only_modular = is_closed_modular and m.get("frontend_profile") == "renderer_only_s2v"
    check_vis = not args.skip_visual_check

    # Mandatory manifests must exist — NO silent fallback!
    c30: list[str] = []
    if not is_closed_e2e_only and args.tier in ("core", "full"):
        c30_p = kit / "manifests/core30_ids.txt"
        if not c30_p.is_file():
            print(f"[ERROR] Missing frozen manifest: {c30_p} (pass correct --kit-dir).", file=sys.stderr)
            sys.exit(2)
        c30 = [l.strip() for l in c30_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    all100 = [f"F2F{i:03d}" for i in range(1, 101)]

    cm_p = kit / "manifests/compact_closed_manifest.json"
    if args.tier == "compact":
        if not cm_p.is_file():
            print(f"[ERROR] Missing frozen compact manifest: {cm_p} (pass correct --kit-dir).", file=sys.stderr)
            sys.exit(2)
        cm = json.loads(cm_p.read_text(encoding="utf-8"))
    else:
        cm = json.loads(cm_p.read_text(encoding="utf-8")) if cm_p.is_file() else {}

    heygen_free_window = bool(
        m.get("system_id") == "heygen"
        and args.tier == "compact"
        and (
            m.get("heygen_free_window") is True
            or "free-115s" in str(m.get("pricing_usd_per_min") or "").lower()
            or "$0" in str(m.get("pricing_usd_per_min") or "")
        )
    )

    report: dict[str, Any] = {
        "submission_dir": str(sub),
        "eval_scope": scope,
        "tier": args.tier,
        "system_id": m.get("system_id"),
        "avatar_mode": m.get("avatar_mode"),
        "execution_mode": m.get("execution_mode"),
        "heygen_free_window": heygen_free_window,
        "run_manifest_ok": (rm.is_file() and len(manifest_issues) == 0),
        "manifest_issues": manifest_issues,
        "checks": {},
    }

    structural_errors: list[str] = []
    if not report["run_manifest_ok"]:
        structural_errors.extend(manifest_issues)

    if m.get("avatar_mode") == "fixed":
        ref_ok = (sub / "ref_persona.png").is_file()
        report["ref_persona_png_ok"] = ref_ok
        if not ref_ok:
            structural_errors.append("missing_ref_persona_png_for_fixed_avatar")

    # 1. F2F (compact: 15 clips; core: 30 clips; full: 100 clips; N/A for closed_e2e_only)
    if is_closed_e2e_only:
        report["checks"]["f2f_passthrough"] = {"status": "N/A (closed_e2e_only platform; Sync-C/D & Face ID scored on e2e_conv)"}
    else:
        if args.tier == "compact":
            f2f_ids = list(cm["f2f_core15_ids"])
            f2f_key = "f2f_compact15"
        elif args.tier == "full":
            f2f_ids = all100
            f2f_key = "f2f_full100"
        else:
            f2f_ids = c30
            f2f_key = "f2f_core30"
        f2f_specs = [{"id": cid, "require_audio": True, "min_dur_s": 3.0, "allow_idle_frozen": False} for cid in f2f_ids]
        report["checks"][f2f_key] = check_cases(sub / "f2f_100", f2f_specs, declared_failed, check_visual=check_vis)

    # 2. Listening (compact: p1 for fixed / p1..p2 for custom Anam; core/full: p1..p5; HeyGen free-window allows >=109s covering [104-110s]!)
    if args.tier == "compact":
        lst_faces = list(cm["listening_faces_custom"]) if (m.get("avatar_mode") == "custom" and m.get("system_id") == "anam") else list(cm["listening_faces_fixed"])
        lst_min_dur = 109.0 if heygen_free_window else 120.0
    else:
        lst_faces = [f"p{i}" for i in range(1, 6)]
        lst_min_dur = 120.0
    lst_specs = [
        {"id": fid, "require_audio": True, "min_dur_s": lst_min_dur, "allow_idle_frozen": True}
        for fid in lst_faces
    ]
    report["checks"]["listening_5x126s"] = check_cases(sub / "listening_5x126s", lst_specs, declared_failed, check_visual=check_vis)

    # 3. Barge-In 1s/2s/5s & E2E Conversation (mandatory for closed_full & closed_e2e_only; N/A for open_heavy_lossless & S2V-only closed_modular)
    if not is_open_heavy and not is_s2v_only_modular:
        bi_specs = [
            {"id": cid, "require_audio": True, "min_dur_s": 5.0, "allow_idle_frozen": False}
            for cid in ("bargein_1s", "bargein_2s", "bargein_5s")
        ]
        report["checks"]["barge_in"] = check_cases(sub / "barge_in", bi_specs, declared_failed, check_visual=check_vis)
        bi_ok, bi_issues = validate_bargein_report(sub / "barge_in/barge_in_report.json")
        report["barge_in_report_json_ok"] = bi_ok
        report["barge_in_report_issues"] = bi_issues
        if not bi_ok:
            structural_errors.extend(bi_issues)
        exp_e2e = int(cm.get("e2e_turn_count", 6)) if args.tier == "compact" else None
        e2e_res, e2e_issues = validate_e2e_conv(
            sub, declared_failed, check_visual=check_vis,
            expected_turns=exp_e2e, allow_partial=args.allow_partial,
        )
        report["checks"]["e2e_conv"] = e2e_res
        if e2e_issues:
            structural_errors.extend(e2e_issues)
    else:
        na_reason = "N/A (renderer-only S2V modular API)" if is_s2v_only_modular else "N/A (renderer-only open model)"
        report["checks"]["barge_in"] = {"status": na_reason}
        report["checks"]["e2e_conv"] = {"status": na_reason}

    # 4. Long-180s (accept long_180s_en.mp4 when language_mode == "en_only_platform"; HeyGen free-window allows >=109s!)
    l180_id = "long_180s_en" if m.get("language_mode") == "en_only_platform" else "long_180s_zh"
    l180_min_dur = 109.0 if heygen_free_window else 170.0
    l180_specs = [{"id": l180_id, "require_audio": True, "min_dur_s": l180_min_dur, "allow_idle_frozen": False}]
    report["checks"]["long_180s"] = check_cases(sub / "long_180s", l180_specs, declared_failed, check_visual=check_vis)
    l180_ok, l180_issues = validate_long180_telemetry(sub / "long_180s/telemetry_180s.json", min_span_s=l180_min_dur)
    report["long_180s_telemetry_ok"] = l180_ok
    report["long_180s_telemetry_issues"] = l180_issues
    if not l180_ok and not is_open_heavy:
        structural_errors.extend(l180_issues)

    # 5. StreamEval (compact: 12 cases [6 spk + 6 lst]; full: 55 cases; N/A for closed_e2e_only)
    se_m = kit / "manifests/streameval_human_aligned_manifest.jsonl"
    if is_closed_e2e_only:
        report["checks"]["streameval_human55"] = {"status": "N/A (closed_e2e_only platform without audio passthrough)"}
    elif se_m.is_file() and (args.tier in ("compact", "full") or ((sub / "streameval_human55").is_dir() and any((sub / "streameval_human55").glob("*.mp4")))):
        se_allow = set(cm["streameval_speaking_base_ids"]) | set(cm["streameval_listening_base_ids"]) if args.tier == "compact" else None
        se_specs = []
        for l in se_m.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            row = json.loads(l)
            if se_allow is not None and str(row.get("base_id") or "") not in se_allow:
                continue
            cid = row["case_id"].replace(".", "_")
            is_speak = row.get("scenario") == "avatar_performance"
            aud_s = float(row.get("audio_total_s") or 1.0)
            se_specs.append({
                "id": cid,
                "require_audio": is_speak,
                "min_dur_s": max(0.8, round(0.85 * aud_s, 2)),
                "allow_idle_frozen": (not is_speak),
            })
        se_key = "streameval_compact12" if args.tier == "compact" else "streameval_human55"
        report["checks"][se_key] = check_cases(sub / "streameval_human55", se_specs, declared_failed, check_visual=check_vis)

    # 6. Optional AMC-452 raw_audio_only audit
    amc_check = validate_amc_predictions(sub / "amc_452/predictions.jsonl")
    report["amc_452_check"] = amc_check
    if amc_check.get("present") and not amc_check.get("valid"):
        structural_errors.append("amc_452_predictions_violate_raw_audio_only")

    total_fail = sum(v.get("gate_fail", 0) for v in report["checks"].values() if isinstance(v, dict) and "gate_fail" in v)
    total_missing = sum(v.get("undeclared_missing_count", 0) for v in report["checks"].values() if isinstance(v, dict) and "undeclared_missing_count" in v)

    report["total_gate_fail"] = total_fail
    report["total_undeclared_missing"] = total_missing
    report["structural_errors"] = structural_errors
    report["hard_gate_passed"] = (
        total_fail == 0
        and len(structural_errors) == 0
        and (args.allow_partial or total_missing == 0)
    )

    out_p = sub / "GATE_REPORT.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[SAVED] {out_p} | hard_gate_passed={report['hard_gate_passed']}")
    if not report["hard_gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
