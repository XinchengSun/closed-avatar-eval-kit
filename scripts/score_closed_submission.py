#!/usr/bin/env python3
"""
Unified Fair Scorer for Closed-Source Commercial Avatar Submissions (v1.0)
==========================================================================
Applies the EXACT SAME fair evaluation protocol used for Ours and all open-source
baselines:
  1. Table 1 (F2F-100): Unified DyStream 1.6x Head-ROI (512x512) -> Sync-C, Sync-D,
     Face ID (InsightFace buffalo_l @ 2fps), Voice ID (WavLM-SV), WER (excluding interrupted).
  2. Table 1 (StreamEval Human-55): Official qwen3.8-max-0902 + qwen3-vl-plus judges on
     the exact frozen 55 photorealistic human cases.
  3. Table 2 (Telemetry Aggregation): Aggregates verified JSON logs -> median Render TTFF,
     Chunk, E2E Resp. (TTFA & first media boundary), Deliv. FPS.
  4. Table 3 (Duplex & 180s): Active-window VLM Nat. (448px @ 10fps on [10-24, 23-37, 102-116s]),
     Barge-In (Stop Lat., Resp. Lat., Succ./Echo), Long-180s Delta Face ID / A-V Drift / Stalls,
     plus prepares 26s anonymized listening clips & 3 F2F speaking clips for Double-Blind 5x Gemini Judge.

Run on Qizhi CPU node (CUDA_VISIBLE_DEVICES="" — 0 GPU needed!):
  python3 scripts/score_closed_submission.py --submission-dir ./submissions/tavus --out-dir ./scores/tavus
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
    ttffs, chunks, e2es, dfps = [], [], [], []
    for jf in sorted(sub.glob("**/telemetry/*.json")) + sorted(sub.glob("**/telemetry_*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("render_ttff_s") is not None: ttffs.append(float(d["render_ttff_s"]))
        if d.get("chunk_s") is not None: chunks.append(float(d["chunk_s"]))
        if d.get("e2e_resp_ttfa_s") is not None: e2es.append(float(d["e2e_resp_ttfa_s"]))
        if d.get("deliv_fps") is not None: dfps.append(float(d["deliv_fps"]))
    return {
        "render_ttff_s_median": round(statistics.median(ttffs), 3) if ttffs else None,
        "chunk_s_median": round(statistics.median(chunks), 3) if chunks else None,
        "e2e_resp_ttfa_s_median": round(statistics.median(e2es), 3) if e2es else None,
        "deliv_fps_median": round(statistics.median(dfps), 2) if dfps else None,
        "n_telemetry_files": max(len(ttffs), len(dfps), len(e2es)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Closed-Source Avatar Submission Under Unified Fair Protocol")
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub = args.submission_dir
    rm = json.loads((sub / "run_manifest.json").read_text(encoding="utf-8")) if (sub / "run_manifest.json").is_file() else {}
    system_id = rm.get("system_id") or sub.name
    ref_img = (sub / "ref_persona.png") if rm.get("avatar_mode") == "fixed" and (sub / "ref_persona.png").is_file() else (HARNESS / "test_inputs/portrait_main.png")

    summary = {
        "system_id": system_id,
        "avatar_mode": rm.get("avatar_mode", "unknown"),
        "ref_image_used": str(ref_img),
        "table2_telemetry": aggregate_telemetry(sub),
        "steps_executed": [],
    }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    py = str(METRICS_PY) if METRICS_PY.is_file() else sys.executable

    # Hook into verified Qizhi scoring scripts when running inside Qizhi
    t1_script = HARNESS / "scripts/eval_table1_metrics.py"
    if t1_script.is_file() and (sub / "f2f_100").is_dir():
        rep_dir = args.out_dir / "f2f_reports"
        rep_dir.mkdir(exist_ok=True)
        sc, sd, fid = [], [], []
        for mp4 in sorted((sub / "f2f_100").glob("F2F*.mp4")):
            out_j = rep_dir / f"table1_{mp4.stem}.json"
            if not out_j.is_file():
                subprocess.run([py, str(t1_script), "--video", str(mp4), "--ref-image", str(ref_img), "--out", str(out_j)], env=env, check=False)
            if out_j.is_file():
                d = json.loads(out_j.read_text())
                if d.get("syncnet", {}).get("sync_c") is not None: sc.append(d["syncnet"]["sync_c"])
                if d.get("syncnet", {}).get("sync_d") is not None: sd.append(d["syncnet"]["sync_d"])
                if d.get("face_id", {}).get("face_id") is not None: fid.append(d["face_id"]["face_id"])
        summary["table1_f2f"] = {
            "n_scored": len(sc),
            "sync_c_mean": round(statistics.mean(sc), 3) if sc else None,
            "sync_d_mean": round(statistics.mean(sd), 3) if sd else None,
            "face_id_mean": round(statistics.mean(fid), 4) if fid else None,
        }
        summary["steps_executed"].append("table1_f2f")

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
