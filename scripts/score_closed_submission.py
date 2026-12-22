#!/usr/bin/env python3
"""
Internal Evaluation-Team Scorer for Returned Avatar Submissions (v1.2)
======================================================================
NOTE FOR EXTERNAL DEPLOYERS:
  You do NOT need to run this script! External deployers only run:
    1) scripts/verify_submission.py   (hard-gate QC)
    2) scripts/pack_submission.sh     (secret scan + .tar.gz handback)
  Our evaluation team runs this script on the central evaluation cluster after receiving
  your submission archive so ALL methods share the exact same ROI crop, SyncNet, ArcFace,
  WavLM-SV, SenseVoice/Whisper, unified OmniJEV StreamEval, and 5x Gemini Double-Blind judges.

Telemetry aggregation rules enforced here:
  - Render TTFF: median strictly across passthrough/speaking telemetry JSONs (EXCLUDES e2e_conv!)
  - Chunk: median across non-null chunk_s (Cloud WebRTC APIs report chunk_s=None -> N/A)
  - E2E Resp. (TTFA): MEAN (per Table 2 paper spec; median also reported for diagnostics) across e2e_conv turns
  - Deliv. FPS: median strictly across steady-state clips with span_s >= 30.0 (excludes short F2F clips!)
  - Sync-C/D & Face ID (^r): falls back to e2e_conv/*.mp4 when eval_scope == "closed_e2e_only" (Nuance)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HARNESS = Path("/inspire/ssd/project/video-generation/public/sunxincheng/tpami_eval_harness")
METRICS_PY = HARNESS / "conda_envs/tpami_metrics/bin/python"


def aggregate_telemetry(sub: Path) -> dict:
    ttffs, chunks, e2es, steady_dfps, wan_rtts = [], [], [], [], []
    for jf in sorted(sub.glob("**/telemetry/*.json")) + sorted(sub.glob("**/telemetry_*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        task = str(d.get("task") or "")
        # EXCLUDE "e2e_conv" from render_ttff_s (E2E turns include ASR+LLM+TTS latency, NOT renderer TTFF!)
        if d.get("render_ttff_s") is not None and task in ("", "f2f_passthrough", "streameval"):
            ttffs.append(float(d["render_ttff_s"]))
        if d.get("chunk_s") is not None:
            chunks.append(float(d["chunk_s"]))
        if d.get("e2e_resp_ttfa_s") is not None and task in ("", "e2e_conv"):
            e2es.append(float(d["e2e_resp_ttfa_s"]))
        if d.get("wan_rtt_ms") is not None:
            wan_rtts.append(float(d["wan_rtt_ms"]))
        # Deliv. FPS MUST only come from steady-state >=30s streams!
        span_s = float(d.get("span_s") or 0.0)
        if d.get("deliv_fps") is not None and (span_s >= 30.0 or task in ("listening_126s", "long_180s")):
            steady_dfps.append(float(d["deliv_fps"]))
    return {
        "render_ttff_s_median": round(statistics.median(ttffs), 3) if ttffs else None,
        "chunk_s_median": round(statistics.median(chunks), 3) if chunks else None,
        "e2e_resp_ttfa_s_mean": round(statistics.mean(e2es), 3) if e2es else None,
        "e2e_resp_ttfa_s_median": round(statistics.median(e2es), 3) if e2es else None,
        "deliv_fps_steady30s_median": round(statistics.median(steady_dfps), 2) if steady_dfps else None,
        "wan_rtt_ms_median": round(statistics.median(wan_rtts), 1) if wan_rtts else None,
        "counts": {"ttff": len(ttffs), "e2e": len(e2es), "steady_dfps": len(steady_dfps), "wan_rtt": len(wan_rtts)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Internal Fair Scorer for Returned Avatar Submissions (v1.1)")
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub = args.submission_dir
    rm = json.loads((sub / "run_manifest.json").read_text(encoding="utf-8")) if (sub / "run_manifest.json").is_file() else {}
    system_id = rm.get("system_id") or sub.name
    ref_img = (
        (sub / "ref_persona.png")
        if rm.get("avatar_mode") == "fixed" and (sub / "ref_persona.png").is_file()
        else (HARNESS / "test_inputs/portrait_main.png")
    )

    summary = {
        "system_id": system_id,
        "eval_scope": rm.get("eval_scope", "unknown"),
        "avatar_mode": rm.get("avatar_mode", "unknown"),
        "execution_mode": rm.get("execution_mode", "unknown"),
        "ref_image_used": str(ref_img),
        "table2_telemetry": aggregate_telemetry(sub),
        "steps_executed": ["table2_telemetry"],
    }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    py = str(METRICS_PY) if METRICS_PY.is_file() else sys.executable

    eval_scope = rm.get("eval_scope", "unknown")
    t1_script = HARNESS / "scripts/eval_table1_metrics.py"
    if eval_scope == "closed_e2e_only":
        speak_dir = sub / "e2e_conv"
        speak_mp4s = sorted(speak_dir.glob("*.mp4")) if speak_dir.is_dir() else []
        speak_source = "e2e_conv (closed_e2e_only fallback; Face ID^r self-consistency)"
    else:
        speak_dir = sub / "f2f_100"
        speak_mp4s = sorted(speak_dir.glob("F2F*.mp4")) if speak_dir.is_dir() else []
        speak_source = "f2f_100"

    if t1_script.is_file() and speak_mp4s:
        rep_dir = args.out_dir / "f2f_reports"
        rep_dir.mkdir(exist_ok=True)
        sc, sd, fid = [], [], []
        for mp4 in speak_mp4s:
            out_j = rep_dir / f"table1_{mp4.stem}.json"
            if not out_j.is_file():
                subprocess.run([py, str(t1_script), "--video", str(mp4), "--ref-image", str(ref_img), "--out", str(out_j)], env=env, check=False)
            if out_j.is_file():
                d = json.loads(out_j.read_text(encoding="utf-8"))
                if d.get("syncnet", {}).get("sync_c") is not None:
                    sc.append(d["syncnet"]["sync_c"])
                if d.get("syncnet", {}).get("sync_d") is not None:
                    sd.append(d["syncnet"]["sync_d"])
                if d.get("face_id", {}).get("face_id") is not None:
                    fid.append(d["face_id"]["face_id"])
        summary["table1_f2f"] = {
            "source": speak_source,
            "n_scored": len(sc),
            "sync_c_mean": round(statistics.mean(sc), 3) if sc else None,
            "sync_d_mean": round(statistics.mean(sd), 3) if sd else None,
            "face_id_mean": round(statistics.mean(fid), 4) if fid else None,
        }
        summary["steps_executed"].append("table1_f2f")
    else:
        summary["cluster_scorer_note"] = (
            f"Central Qizhi cluster scripts not mounted locally (or 0 clips in {speak_source}); "
            "ran telemetry aggregation only."
        )
        summary["table1_speaking_source_planned"] = speak_source
        summary["table1_speaking_clips_detected"] = len(speak_mp4s)

    bi_rep = sub / "barge_in/barge_in_report.json"
    if bi_rep.is_file():
        summary["table3_barge_in"] = json.loads(bi_rep.read_text(encoding="utf-8"))
        summary["steps_executed"].append("table3_barge_in")

    out_summary = args.out_dir / f"{system_id}_fair_eval_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[OK] Fair evaluation summary saved -> {out_summary}")


if __name__ == "__main__":
    main()
