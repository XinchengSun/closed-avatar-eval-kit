#!/usr/bin/env python3
"""
Unified Closed-Source Commercial Avatar Capture & Telemetry Harness (v1.0)
==========================================================================
Provides standardized timing hooks, directory creation, and JSON telemetry logging
for Table 2 (Render TTFF, Chunk, E2E Resp., Deliv. FPS) and Table 3 (Barge-In Stop/Resp
Latency, Echo Self-Trigger, 180s Frame PTS & Stalls > 200ms).

Plug your platform's WebRTC/SDK client into `CommercialAvatarClient` below and run:
  python3 scripts/capture_closed_api_template.py \
    --system tavus --avatar-mode fixed --kit-dir . --out-dir ./submissions/tavus --tier core
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class TurnTelemetry:
    case_id: str
    task: str
    system_id: str
    t_request_sent_ms: float
    t_utterance_end_ms: float
    t_first_audio_ms: float | None = None
    t_first_video_ms: float | None = None
    t_first_media_boundary_ms: float | None = None
    chunk_s: float | None = None
    frame_pts_ms: list[float] = field(default_factory=list)
    # Barge-in fields (only for task == "barge_in")
    bargein_delay_s: float | None = None
    t_interrupt_sent_ms: float | None = None
    t_assistant_stop_ms: float | None = None
    t_next_reply_first_audio_ms: float | None = None
    graceful: bool | None = None
    echo_self_trigger_count: int = 0
    notes: str = ""

    def summarize(self) -> dict[str, Any]:
        e2e_ttfa_s = (
            round((self.t_first_audio_ms - self.t_utterance_end_ms) / 1000.0, 4)
            if self.t_first_audio_ms is not None
            else None
        )
        render_ttff_s = (
            round((self.t_first_video_ms - self.t_request_sent_ms) / 1000.0, 4)
            if self.t_first_video_ms is not None
            else None
        )
        first_media_s = (
            round((self.t_first_media_boundary_ms - self.t_utterance_end_ms) / 1000.0, 4)
            if self.t_first_media_boundary_ms is not None
            else None
        )
        deliv_fps = None
        stalls_gt_200ms = 0
        if len(self.frame_pts_ms) >= 2:
            span_s = (self.frame_pts_ms[-1] - self.frame_pts_ms[0]) / 1000.0
            if span_s > 0:
                deliv_fps = round((len(self.frame_pts_ms) - 1) / span_s, 3)
            gaps = [b - a for a, b in zip(self.frame_pts_ms, self.frame_pts_ms[1:])]
            stalls_gt_200ms = sum(1 for g in gaps if g > 200.0)
        stop_lat_ms = (
            round(self.t_assistant_stop_ms - self.t_interrupt_sent_ms, 2)
            if (self.t_assistant_stop_ms is not None and self.t_interrupt_sent_ms is not None)
            else None
        )
        bargein_resp_s = (
            round((self.t_next_reply_first_audio_ms - self.t_interrupt_sent_ms) / 1000.0, 4)
            if (self.t_next_reply_first_audio_ms is not None and self.t_interrupt_sent_ms is not None)
            else None
        )
        return {
            "case_id": self.case_id,
            "task": self.task,
            "system_id": self.system_id,
            "render_ttff_s": render_ttff_s,
            "chunk_s": self.chunk_s,
            "e2e_resp_ttfa_s": e2e_ttfa_s,
            "first_media_boundary_s": first_media_s,
            "deliv_fps": deliv_fps,
            "stalls_gt_200ms": stalls_gt_200ms,
            "n_frames": len(self.frame_pts_ms),
            "bargein_delay_s": self.bargein_delay_s,
            "stop_lat_ms": stop_lat_ms,
            "bargein_resp_lat_s": bargein_resp_s,
            "graceful": self.graceful,
            "echo_self_trigger_count": self.echo_self_trigger_count,
            "notes": self.notes,
        }


class CommercialAvatarClient:
    """Subclass this adapter for nuance / tavus / beyond / anam / heygen."""

    def __init__(self, system_id: str, avatar_mode: str):
        self.system_id = system_id
        self.avatar_mode = avatar_mode

    def warmup(self, ref_image: Path | None) -> None:
        """Connect WebRTC/API session and run 1 warmup turn (excluded from TTFF/E2E stats)."""
        raise NotImplementedError("Implement WebRTC/API warmup for your commercial platform.")

    def run_speaking_case(self, case_id: str, wav_16k: Path, ref_image: Path | None, out_mp4: Path) -> TurnTelemetry:
        """Feed wav_16k (or text/audio prompt per platform) and record native MP4 + TurnTelemetry."""
        raise NotImplementedError("Implement speaking capture -> MP4 + TurnTelemetry.")

    def run_listening_case(self, face_id: str, user_wav_126s: Path, ref_image: Path | None, out_mp4: Path) -> TurnTelemetry:
        """Stream 126s user speech while avatar listens; mux time-aligned user audio into out_mp4."""
        raise NotImplementedError("Implement active-listening capture -> 126s MP4 + TurnTelemetry.")

    def run_bargein_case(self, delay_s: float, out_mp4: Path) -> TurnTelemetry:
        """Trigger user speech interruption at delay_s (1.0 / 2.0 / 5.0s) into assistant turn."""
        raise NotImplementedError("Implement barge-in capture -> MP4 + TurnTelemetry.")


def init_submission_skeleton(out_dir: Path, system_id: str, avatar_mode: str, plan_cost: str) -> None:
    for sub in [
        "f2f_100/telemetry",
        "streameval_human55/telemetry",
        "listening_5x126s/telemetry",
        "barge_in",
        "long_180s",
        "amc_452",
    ]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "closed_avatar_submission/1.0",
        "system_id": system_id,
        "avatar_mode": avatar_mode,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sdk_or_api_version": "FILL_ME",
        "pricing_usd_per_min": plan_cost,
        "frontend_profile": "native_s2s | cascaded | full_stack_closed",
        "frontend_components": "GPT-Live (or QwenAudio) + pipecat_dystream/gpt_live 4-state FSM + optional MeanVC2 (or Paraformer+qwen3.6-flash+VoxCPM2)",
        "modular_stack_note": "Required for modular video APIs (e.g. beyond): must match our exact frontend Components #1-#3.",
        "fair_eval_rules_acked": True,
    }
    mp = out_dir / "run_manifest.json"
    if not mp.exists():
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INIT] Submission skeleton ready at {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-Source Commercial Avatar Capture & Telemetry Harness")
    ap.add_argument("--system", required=True, choices=["nuance", "tavus", "beyond", "anam", "heygen"])
    ap.add_argument("--avatar-mode", required=True, choices=["fixed", "custom"])
    ap.add_argument("--kit-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tier", choices=["core", "full"], default="core")
    ap.add_argument("--plan-cost", default="TBD")
    ap.add_argument("--init-only", action="store_true", help="Create clean standardized submission directory & manifest only")
    args = ap.parse_args()

    init_submission_skeleton(args.out_dir, args.system, args.avatar_mode, args.plan_cost)
    if args.init_only:
        print("[OK] Skeleton created. Fill SDK adapter in CommercialAvatarClient or drop captured MP4s + telemetry JSONs.")
        return

    print("[INFO] Ready to iterate frozen manifests from", args.kit_dir)
    print("       Implement CommercialAvatarClient methods for", args.system, "and re-run without --init-only.")


if __name__ == "__main__":
    main()
