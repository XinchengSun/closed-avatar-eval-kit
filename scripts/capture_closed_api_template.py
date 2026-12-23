#!/usr/bin/env python3
"""
Unified Avatar Capture, Lossless Attestation & Telemetry Harness (v1.2)
=======================================================================
Supports BOTH:
  - 5 Closed-Source Commercial Systems: nuance, tavus, beyond, anam, heygen
  - 3 Rescued Heavy Open-Source Models: aptavatar_14b, taomate_r1, vidu_s3_pro (plus custom_open)

Provides standardized timing hooks, directory creation, lossless-reproduction
attestation, and JSON telemetry logging for Table 2 (warm-onset Render TTFF,
Chunk=N/A for Cloud WebRTC APIs, E2E Resp., Deliv. FPS, WAN RTT & packet loss)
and Table 3 (Barge-In Stop/Resp Latency, Echo Self-Trigger, 180s Frame PTS & Stalls > 200ms).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CLOSED_SYSTEMS = {"nuance", "tavus", "beyond", "anam", "heygen"}
OPEN_HEAVY_SYSTEMS = {"aptavatar_14b", "taomate_r1", "vidu_s3_pro", "custom_open"}
ALL_SYSTEMS = sorted(CLOSED_SYSTEMS | OPEN_HEAVY_SYSTEMS)


@dataclass
class TurnTelemetry:
    case_id: str
    task: str  # "f2f_passthrough" | "e2e_conv" | "streameval" | "listening_126s" | "barge_in" | "long_180s"
    system_id: str
    t_request_sent_ms: float
    t_utterance_end_ms: float
    t_first_audio_chunk_sent_ms: float | None = None    # Warm-session passthrough first PCM chunk TX timestamp
    t_audio_or_lip_onset_ms: float | None = None        # min(t_rx_audio_energy_onset, t_lip_aperture_onset_gt_3sigma)
    t_first_audio_ms: float | None = None
    t_first_video_ms: float | None = None
    t_first_media_boundary_ms: float | None = None      # max(t_first_audio_ms, t_first_video_ms) when synced
    chunk_s: float | None = None                        # MUST stay None (N/A) for all 5 Cloud WebRTC APIs!
    wan_rtt_ms: float | None = None                     # Clean direct-network WAN RTT to API media edge
    packet_loss_pct: float | None = None                # Observed WebRTC receiver packet loss (%)
    frame_pts_ms: list[float] = field(default_factory=list)  # wall-clock receiver timestamps of unique decoded frames
    av_drift_ms: float | None = None
    # Barge-in fields (only for task == "barge_in")
    bargein_delay_s: float | None = None
    t_interrupt_sent_ms: float | None = None            # When user's interrupting speech STARTS
    t_interrupt_utterance_end_ms: float | None = None   # When user's interrupting speech ENDS (required for resp_lat_s)
    t_assistant_stop_ms: float | None = None            # When assistant's old speech STOPS (client-perceived for Cloud WebRTC)
    t_next_reply_first_audio_ms: float | None = None    # When assistant's NEW reply first audio arrives
    graceful: bool | None = None
    echo_self_trigger_count: int = 0
    notes: str = ""

    def summarize(self, include_pts: bool = False) -> dict[str, Any]:
        e2e_ttfa_s = (
            round((self.t_first_audio_ms - self.t_utterance_end_ms) / 1000.0, 4)
            if self.t_first_audio_ms is not None
            else None
        )
        # Warm WebRTC sessions always emit idle video frames immediately; NEVER measure Render TTFF
        # from raw t_first_video_ms on warm cloud sessions! Use onset (audio energy or lip > base+3sigma)
        # minus first audio chunk TX timestamp whenever available.
        if self.t_audio_or_lip_onset_ms is not None:
            t_tx = (
                self.t_first_audio_chunk_sent_ms
                if self.t_first_audio_chunk_sent_ms is not None
                else self.t_request_sent_ms
            )
            render_ttff_s = round(max(0.0, (self.t_audio_or_lip_onset_ms - t_tx) / 1000.0), 4)
        elif self.system_id not in CLOSED_SYSTEMS and self.t_first_video_ms is not None:
            render_ttff_s = round((self.t_first_video_ms - self.t_request_sent_ms) / 1000.0, 4)
        else:
            render_ttff_s = None
        first_media_ms = self.t_first_media_boundary_ms
        if first_media_ms is None and self.t_first_audio_ms is not None and self.t_first_video_ms is not None:
            first_media_ms = max(self.t_first_audio_ms, self.t_first_video_ms)
        first_media_s = (
            round((first_media_ms - self.t_utterance_end_ms) / 1000.0, 4)
            if first_media_ms is not None
            else None
        )
        deliv_fps = None
        span_s = 0.0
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
        # Resp. Lat. MUST be measured from the END of user's interrupting utterance
        resp_lat_s = (
            round((self.t_next_reply_first_audio_ms - self.t_interrupt_utterance_end_ms) / 1000.0, 4)
            if (self.t_next_reply_first_audio_ms is not None and self.t_interrupt_utterance_end_ms is not None)
            else None
        )
        # Enforce chunk_s = None (N/A) for all 5 Cloud WebRTC APIs (playout pacing hides server chunking)
        chunk_s_out = None if self.system_id in CLOSED_SYSTEMS else self.chunk_s
        out: dict[str, Any] = {
            "case_id": self.case_id,
            "task": self.task,
            "system_id": self.system_id,
            "render_ttff_s": render_ttff_s,
            "chunk_s": chunk_s_out,
            "e2e_resp_ttfa_s": e2e_ttfa_s,
            "first_media_boundary_s": first_media_s,
            "wan_rtt_ms": self.wan_rtt_ms,
            "packet_loss_pct": self.packet_loss_pct,
            "deliv_fps": deliv_fps,
            "span_s": round(span_s, 3),
            "av_drift_ms": self.av_drift_ms,
            "stalls_gt_200ms": stalls_gt_200ms,
            "n_frames": len(self.frame_pts_ms),
            "bargein_delay_s": self.bargein_delay_s,
            "stop_lat_ms": stop_lat_ms,
            "resp_lat_s": resp_lat_s,
            "graceful": self.graceful,
            "echo_self_trigger_count": self.echo_self_trigger_count,
            "notes": self.notes,
        }
        if include_pts or self.task == "long_180s":
            out["frame_pts_ms"] = self.frame_pts_ms
        return out


def write_bargein_report(out_path: Path, trials: list[TurnTelemetry]) -> dict[str, Any]:
    """Write standardized barge_in/barge_in_report.json matching verify_submission.py & score_closed_submission.py."""
    rows = [t.summarize(include_pts=False) for t in trials]
    stops = [r["stop_lat_ms"] for r in rows if r.get("stop_lat_ms") is not None]
    resps = [r["resp_lat_s"] for r in rows if r.get("resp_lat_s") is not None]
    succs = [1 if r.get("graceful") else 0 for r in rows if r.get("graceful") is not None]
    echo_total = sum(int(r.get("echo_self_trigger_count") or 0) for r in rows)
    payload = {
        "schema_version": "barge_in_report/1.1",
        "trials": rows,
        "summary": {
            "n_trials": len(rows),
            "stop_lat_ms_mean": round(statistics.mean(stops), 2) if stops else None,
            "resp_lat_s_mean": round(statistics.mean(resps), 3) if resps else None,
            "success_rate_pct": round(100.0 * sum(succs) / len(succs), 1) if succs else None,
            "echo_self_trigger_total": echo_total,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


class CommercialAvatarClient:
    """Subclass this adapter for nuance / tavus / beyond / anam / heygen (or open heavy runners)."""

    def __init__(self, system_id: str, avatar_mode: str):
        self.system_id = system_id
        self.avatar_mode = avatar_mode

    def warmup(self, ref_image: Path | None) -> None:
        """Connect WebRTC/API session (or load GPU model) and run 1 warmup turn (excluded from TTFF/E2E)."""
        raise NotImplementedError

    def run_speaking_case(self, case_id: str, wav_16k: Path, ref_image: Path | None, out_mp4: Path) -> TurnTelemetry:
        """Feed wav_16k (Passthrough/Echo/LITE or open A2V) and record native MP4 + TurnTelemetry."""
        raise NotImplementedError

    def run_e2e_conv_case(self, case_id: str, user_wav_16k: Path, out_mp4: Path) -> tuple[TurnTelemetry, str, bool]:
        """Full-stack conversation turn for Voice ID, WER (vs platform LLM text), and E2E Resp.
        Returns (TurnTelemetry, assistant_llm_text, was_interrupted).
        """
        raise NotImplementedError

    def run_streameval_case(self, case_id: str, scenario: str, portrait: Path, audio_wavs: list[Path], out_mp4: Path) -> TurnTelemetry:
        """Run one StreamEval Human-55 case (avatar_performance or conversational_avatar)."""
        raise NotImplementedError

    def run_listening_case(self, face_id: str, user_wav_126s: Path, ref_image: Path | None, out_mp4: Path) -> TurnTelemetry:
        """Stream 126s user speech with locked silent-listener prompt; trim warmup so video t=0 aligns with WAV t=0."""
        raise NotImplementedError

    def run_bargein_case(self, delay_s: float, interrupt_wav_3s: Path, out_mp4: Path) -> TurnTelemetry:
        """Inject standardized 3.0s interruption audio at delay_s (1.0 / 2.0 / 5.0s) into assistant monologue."""
        raise NotImplementedError

    def run_long_180s_case(self, wav_180s: Path, ref_image: Path | None, out_mp4: Path) -> TurnTelemetry:
        """Generate 180s speaking video and log unique decoded frame_pts_ms for stalls > 200ms."""
        raise NotImplementedError

    def run_amc_case(self, session_row: dict[str, Any], wav_dir: Path, out_wav: Path) -> dict[str, Any]:
        """Run one AMC-452 multi-turn raw-audio-only session (NEVER feed user_transcript!)."""
        raise NotImplementedError


def init_submission_skeleton(
    out_dir: Path,
    system_id: str,
    avatar_mode: str,
    plan_cost: str,
    execution_mode: str,
    tier: str,
    force_manifest: bool = False,
    extra_fields: dict[str, Any] | None = None,
    update_existing: dict[str, Any] | None = None,
) -> None:
    is_open_heavy = system_id in OPEN_HEAVY_SYSTEMS
    is_beyond = system_id == "beyond"
    is_nuance = system_id == "nuance"
    subdirs = [
        "listening_5x126s/telemetry",
        "long_180s",
    ]
    if not is_nuance:
        subdirs.extend(["f2f_100/telemetry", "streameval_human55/telemetry"])
    if not is_open_heavy and not is_beyond:
        subdirs.extend(["e2e_conv/telemetry", "barge_in"])
    for sub in subdirs:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    if is_open_heavy:
        default_frontend_profile = "renderer_only_open_source"
        default_frontend_components = "N/A (renderer-only open baseline)"
        eval_scope = "open_heavy_lossless"
    elif is_beyond:
        default_frontend_profile = "renderer_only_s2v"
        default_frontend_components = "N/A (pure Speech-to-Video LiveKit DataStreamAudioOutput API; E2E/Barge-In/AMC=N/A)"
        eval_scope = "closed_modular"
    elif is_nuance:
        default_frontend_profile = "full_stack_closed"
        default_frontend_components = "N/A (platform native EN-only full-stack E2E conversational API)"
        eval_scope = "closed_e2e_only"
    else:
        default_frontend_profile = "full_stack_closed"
        default_frontend_components = "N/A (platform native full-stack)"
        eval_scope = "closed_full"

    default_lang = "en_only_platform" if is_nuance else "zh_primary_en_streameval_amc"
    default_se_mode = (
        "not_applicable_e2e_only"
        if is_nuance
        else ("per_case_55_portraits" if system_id == "anam" else "single_avatar_quota_fallback")
    )

    default_sdk_map = {
        "tavus": "tavusapi v2 + daily-python>=0.40.0",
        "heygen": "liveavatar v1 + livekit",
        "anam": "anam-sdk>=0.17.0 (cara-4.1)",
        "nuance": "nuance v1 + livekit (nuplex 1.0)",
        "beyond": "bey v1 + livekit-plugins-bey",
    }
    default_reso_map = {
        "tavus": "720p/1080p (recorded native)",
        "heygen": "720p (recorded native)",
        "anam": "768p (recorded native)",
        "nuance": "720p (recorded native)",
        "beyond": "1080p (recorded native)",
    }

    manifest = {
        "schema_version": "avatar_fair_submission/1.2",
        "system_id": system_id,
        "eval_scope": eval_scope,
        "tier": tier,
        "avatar_mode": avatar_mode,
        "streameval_portrait_mode": default_se_mode,
        "language_mode": default_lang,
        "execution_mode": execution_mode,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sdk_or_api_version": default_sdk_map.get(system_id, "FILL_ME"),
        "pricing_usd_per_min": "0 (self-hosted GPU)" if is_open_heavy else plan_cost,
        "frontend_profile": default_frontend_profile,
        "frontend_components": default_frontend_components,
        "audio_leveling_frontend": "none",
        "lossless_reproduction_attestation": {
            "repo_url_and_commit_sha": "N/A (closed API)" if not is_open_heavy else "FILL_ME",
            "checkpoint_variant": "cloud_api" if not is_open_heavy else "official_bf16 | official_w4a8 | official_fp8",
            "resolution_native": default_reso_map.get(system_id, "FILL_ME (e.g. 720p / 768p / 1080p)"),
            "denoising_steps_official": "cloud_api" if not is_open_heavy else "FILL_ME",
            "cfg_scale_official": "official_default",
            "non_official_degradation": False,
            "table2_native_vram_note": (
                "Cloud API (server VRAM undisclosed)"
                if not is_open_heavy
                else "FILL_ME (e.g. Native 2x48GB OOM; ran lossless block offload for Table 1 & 3)"
            ),
        },
        "failed_cases": [],
        "fair_eval_rules_acked": True,
    }
    if extra_fields:
        manifest.update(extra_fields)
    mp = out_dir / "run_manifest.json"
    if mp.exists() and not force_manifest:
        if update_existing:
            try:
                cur = json.loads(mp.read_text(encoding="utf-8"))
                cur.update(update_existing)
                mp.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        else:
            print(f"[WARN] {mp} already exists; keeping existing file (pass --force-manifest to overwrite).", file=sys.stderr)
    else:
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INIT] Submission skeleton ready at {out_dir} (eval_scope={manifest['eval_scope']}, tier={tier})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Avatar Fair Evaluation Capture & Telemetry Harness (v1.3)")
    ap.add_argument("--system", required=True, choices=ALL_SYSTEMS)
    ap.add_argument("--avatar-mode", required=True, choices=["fixed", "custom"])
    ap.add_argument(
        "--execution-mode",
        default="cloud_api",
        choices=[
            "cloud_api",
            "native_multi_gpu",
            "block_cpu_offload_lossless",
            "two_stage_pipeline_lossless",
            "tcp_pipeline_parallel_lossless",
        ],
    )
    ap.add_argument("--kit-dir", type=Path, default=Path("./eval_ws"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="compact")
    ap.add_argument("--plan-cost", default="TBD")
    ap.add_argument("--force-manifest", action="store_true", help="Overwrite existing run_manifest.json")
    ap.add_argument("--init-only", action="store_true", help="Create standardized submission directory & manifest only")
    args = ap.parse_args()

    exec_mode = args.execution_mode
    if args.system in OPEN_HEAVY_SYSTEMS and exec_mode == "cloud_api":
        exec_mode = "block_cpu_offload_lossless"

    init_submission_skeleton(
        args.out_dir, args.system, args.avatar_mode, args.plan_cost, exec_mode, args.tier, force_manifest=args.force_manifest
    )
    if args.init_only:
        print("[OK] Skeleton created. Fill placeholders in run_manifest.json before running verify_submission.py.")
        return

    print("[INFO] Ready to iterate frozen manifests from", args.kit_dir)
    print("       Subclass CommercialAvatarClient for", args.system, "and re-run without --init-only.")


if __name__ == "__main__":
    main()
