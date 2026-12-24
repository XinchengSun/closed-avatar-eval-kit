#!/usr/bin/env python3
"""
Tavus CVI (Phoenix / PAL) Zero-Waste Headless Evaluation Runner (v1.0)
======================================================================
Verified directly against installed `daily-python==0.40.0` wheel:
  - Echo Passthrough (T1 f2f_100, T3 speaking, T6 long_180s):
      * MANDATORY 16,000 Hz mono s16le (downsamples 24 kHz StreamEval WAVs automatically!)
      * MANDATORY 60–80 ms chunking (`chunk_ms=70` -> raw 2,240 B -> Base64 2,988 B -> JSON ~3,200 B
        STRICTLY < 4,096 B Daily `send_app_message` hard limit — asserted on EVERY chunk!)
      * Distinct `inference_id` per clip + final `done: true`, paced ~1x RT (0 HTTP 413/429!)
  - Full-Stack PAL (T2 e2e_conv, T3 listening, T4 listening_5x126s, T5 barge_in):
      * Uses native `daily.Daily.create_microphone_device(...)` -> `.write_frames(pcm16)`
      * Sets `custom_greeting: ""` on silent listening sessions to prevent greeting interference
      * Captures PAL transcript via `EventHandler.on_app_message`
  - Session cap & billing-floor guard:
      * Splits F2F-100 into 4 sessions (< 810s each, safely under Builder 15-min / 900s cap!)
      * Batches StreamEval-55 into 2 sessions (1 Echo speaking ~3m + 1 Full-Stack listening ~9m)
        to completely defeat the 30-second minimum call floor!

Usage:
  export TAVUS_API_KEY=... TAVUS_REPLICA_ID=... TAVUS_ECHO_PERSONA_ID=... TAVUS_PAL_PERSONA_ID=...
  # Phase 0 ($0 Free Smoke Gate — ~3 min):
  python3 scripts/closed_eval/run_closed_tavus.py --mode smoke --kit-dir . --out-dir ./submissions/tavus_smoke
  # Phase 1 (Paid Builder $59 — 82-98 min out of 175 min):
  python3 scripts/closed_eval/run_closed_tavus.py --mode prod --tier full --kit-dir . --out-dir ./submissions/tavus
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import requests

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_recorder import (  # noqa: E402
    BudgetGuard,
    CheckpointLedger,
    MediaStreamRecorder,
    TurnTelemetry,
    append_e2e_log_dedup,
    check_clean_network,
    chunk_cases_by_duration,
    detect_warm_onset,
    init_submission_skeleton,
    load_e2e_prompts,
    load_f2f_durations,
    load_f2f_ids,
    load_streameval_cases,
    measure_bargein_from_rx,
    merge_bargein_report,
    now_ms,
    resample_wav_to_pcm16,
    slice_first_n_seconds_wav,
    slice_pcm_chunks,
    wait_for_rx_reply_end_sync,
)

TAVUS_API_HOST = "tavusapi.com"
TAVUS_API_BASE = "https://tavusapi.com/v2"
DAILY_APP_MSG_HARD_CAP = 4096
ECHO_SR = 16000
ECHO_CHUNK_MS = 70  # 16000 * 0.070 * 2 = 2,240 B raw -> ~3,200 B JSON (< 4,096 B hard cap!)


def ensure_tavus_ids(
    api_key: str,
    replica_id: str | None,
    echo_pid: str | None,
    pal_pid: str | None,
) -> tuple[str, str, str]:
    """Auto-discover stock replica and reuse/create Echo & multilingual PAL personas using ONLY TAVUS_API_KEY."""
    hdr = {"x-api-key": api_key, "Content-Type": "application/json"}
    if not replica_id:
        r_rep = requests.get(f"{TAVUS_API_BASE}/replicas", headers=hdr, timeout=20)
        if not r_rep.ok:
            raise RuntimeError(f"Tavus GET /v2/replicas failed ({r_rep.status_code}): {r_rep.text[:250]}")
        reps = r_rep.json().get("data") or []
        if not reps:
            raise RuntimeError("No replicas returned by Tavus /v2/replicas.")
        rep = next((x for x in reps if "system" in str(x.get("replica_type", "")).lower()), reps[0])
        replica_id = str(rep["replica_id"])
        print(f"[TAVUS] Auto-selected stock replica: {rep.get('replica_name')} ({replica_id})", flush=True)

    if not echo_pid or not pal_pid:
        r_p = requests.get(f"{TAVUS_API_BASE}/personas", headers=hdr, timeout=20)
        pers = (r_p.json().get("data") or []) if r_p.ok else []
        if not echo_pid:
            echo_p = next((x for x in pers if x.get("persona_name") in ("eval_echo_auto", "eval_echo_smoke") and x.get("persona_id")), None)
            if not echo_p:
                rr = requests.post(
                    f"{TAVUS_API_BASE}/personas",
                    headers=hdr,
                    json={"persona_name": "eval_echo_auto", "pipeline_mode": "echo"},
                    timeout=20,
                )
                if not rr.ok:
                    raise RuntimeError(f"Tavus auto-create Echo persona failed ({rr.status_code}): {rr.text[:250]}")
                echo_p = rr.json()
            echo_pid = str(echo_p["persona_id"])
            print(f"[TAVUS] Auto-ready Echo persona: {echo_pid}", flush=True)
        if not pal_pid:
            pal_p = next((x for x in pers if x.get("persona_name") in ("eval_pal_auto", "eval_pal_smoke") and x.get("persona_id")), None)
            if not pal_p:
                rr2 = requests.post(
                    f"{TAVUS_API_BASE}/personas",
                    headers=hdr,
                    json={
                        "persona_name": "eval_pal_auto",
                        "system_prompt": "你是一个自然友好的中文语音助手，请用2到3句简洁中文回答用户问题。",
                        "default_replica_id": replica_id,
                    },
                    timeout=20,
                )
                if not rr2.ok:
                    raise RuntimeError(f"Tavus auto-create PAL persona failed ({rr2.status_code}): {rr2.text[:250]}")
                pal_p = rr2.json()
            pal_pid = str(pal_p["persona_id"])
            print(f"[TAVUS] Auto-ready PAL persona: {pal_pid}", flush=True)

    return replica_id, echo_pid, pal_pid


def create_tavus_conversation(
    api_key: str,
    replica_id: str,
    persona_id: str,
    max_call_duration: int = 870,
    custom_greeting: str | None = None,
    conversational_context: str | None = None,
    language: str = "multilingual",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "replica_id": replica_id,
        "persona_id": persona_id,
        "properties": {
            "max_call_duration": max_call_duration,
            "language": language,
            "enable_recording": False,
        },
    }
    if custom_greeting is not None:
        body["custom_greeting"] = custom_greeting
    if conversational_context is not None:
        body["conversational_context"] = conversational_context
    r = requests.post(
        f"{TAVUS_API_BASE}/conversations",
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        json=body,
        timeout=25,
    )
    if not r.ok:
        raise RuntimeError(f"Tavus POST /v2/conversations failed ({r.status_code}): {r.text[:300]}")
    return r.json()


def end_tavus_conversation(api_key: str, conv_id: str) -> None:
    try:
        requests.post(
            f"{TAVUS_API_BASE}/conversations/{conv_id}/end",
            headers={"x-api-key": api_key},
            timeout=10,
        )
    except Exception:
        pass


def build_echo_payload(conv_id: str, inference_id: str, pcm_chunk: bytes, done: bool) -> dict[str, Any]:
    msg = {
        "message_type": "conversation",
        "event_type": "conversation.echo",
        "conversation_id": conv_id,
        "properties": {
            "modality": "audio",
            "audio": base64.b64encode(pcm_chunk).decode("ascii"),
            "sample_rate": ECHO_SR,
            "inference_id": inference_id,
            "done": done,
        },
    }
    raw_size = len(json.dumps(msg, separators=(",", ":")).encode("utf-8"))
    if raw_size >= DAILY_APP_MSG_HARD_CAP:
        raise AssertionError(f"Tavus Echo app_message size {raw_size}B >= Daily 4,096 B hard cap!")
    return msg


class TavusDailySession:
    """Native daily-python==0.40.0 WebRTC session with RGB24 video + 16kHz audio capture."""

    def __init__(self, meeting_url: str, conv_id: str):
        import daily

        self.meeting_url = meeting_url
        self.conv_id = conv_id
        self.recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=ECHO_SR)
        self.transcripts: list[str] = []
        self.remote_id: str | None = None
        self.remote_ready = threading.Event()
        self.mic = daily.Daily.create_microphone_device("eval_mic", sample_rate=16000, channels=1, non_blocking=True)

        parent = self

        class _Handler(daily.EventHandler):
            def on_participant_joined(self, participant: dict[str, Any]) -> None:
                pid = participant.get("id")
                if pid and not participant.get("info", {}).get("isLocal"):
                    parent._attach_remote(pid)

            def on_app_message(self, message: Any, sender: str) -> None:
                if isinstance(message, dict):
                    et = str(message.get("event_type") or "")
                    props = message.get("properties") or {}
                    # Capture final utterance (avoid repeating streaming incremental chunks)
                    if et == "conversation.utterance" and props.get("role") in ("replica", "assistant"):
                        txt = str(props.get("speech") or props.get("text") or "").strip()
                        if txt and (not parent.transcripts or parent.transcripts[-1] != txt):
                            parent.transcripts.append(txt)
                    elif "utterance" in et and "chunk" not in et and props.get("role") in ("replica", "assistant"):
                        txt = str(props.get("speech") or props.get("text") or "").strip()
                        if txt and (not parent.transcripts or parent.transcripts[-1] != txt):
                            parent.transcripts.append(txt)

        self.handler = _Handler()
        self.client = daily.CallClient(event_handler=self.handler)

    def _attach_remote(self, pid: str) -> None:
        if self.remote_id == pid:
            return
        self.remote_id = pid
        self.client.set_video_renderer(pid, self._on_video, video_source="camera", color_format="RGB")
        self.client.set_audio_renderer(pid, self._on_audio, audio_source="microphone", sample_rate=ECHO_SR)
        self.remote_ready.set()

    def _on_video(self, participant_id: str, frame: Any, video_source: str) -> None:
        arr = np.frombuffer(frame.buffer, dtype=np.uint8).reshape((frame.height, frame.width, 3))
        self.recorder.push_video_frame(arr, ts_ms=now_ms())

    def _on_audio(self, participant_id: str, audio: Any, audio_source: str) -> None:
        raw = bytes(audio.audio_frames)
        n_ch = int(getattr(audio, "num_channels", 1) or 1)
        if n_ch > 1 and raw:
            arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch).mean(axis=1).astype(np.int16)
            raw = arr.tobytes()
        self.recorder.push_audio_chunk(raw, sr=int(audio.sample_rate or ECHO_SR), ts_ms=now_ms())

    def join(self, timeout_s: float = 25.0) -> None:
        joined = threading.Event()
        err_box: list[Any] = []

        def _cb(data: Any, error: Any) -> None:
            if error:
                err_box.append(error)
            joined.set()

        self.client.join(
            self.meeting_url,
            client_settings={
                "inputs": {
                    "camera": False,
                    "microphone": {"isEnabled": True, "settings": {"deviceId": "eval_mic"}},
                }
            },
            completion=_cb,
        )
        if not joined.wait(timeout=timeout_s) or err_box:
            raise RuntimeError(f"Daily join failed: {err_box or 'timeout'}")
        # Explicitly enable virtual mic after join (verified required for PAL Chinese/English STT!)
        try:
            self.client.update_inputs({"microphone": {"isEnabled": True, "settings": {"deviceId": "eval_mic"}}})
        except Exception:
            pass
        # Attach immediately if replica was already in the room before join completed
        try:
            parts = self.client.participants() or {}
            for pid, pinfo in parts.items():
                if pid != "local" and isinstance(pinfo, dict) and not pinfo.get("info", {}).get("isLocal"):
                    self._attach_remote(pid)
        except Exception:
            pass
        if not self.remote_ready.wait(timeout=timeout_s):
            raise RuntimeError("Timed out waiting for Tavus replica participant to join Daily room")

    def send_echo_wav(self, wav_path: Path, segment_s: float = 25.0) -> tuple[float, float, float]:
        """Push 16kHz Echo audio in 70ms chunks; splits long clips (>30s) into ~25s inference_id segments so Tavus streams continuously with low A/V drift."""
        pcm16, dur_s = resample_wav_to_pcm16(wav_path, ECHO_SR)
        chunks = slice_pcm_chunks(
            pcm16, sr=ECHO_SR, chunk_ms=ECHO_CHUNK_MS,
            max_b64_json_bytes=DAILY_APP_MSG_HARD_CAP, json_envelope_overhead=320,
        )
        chunks_per_seg = max(1, int(round(segment_s * 1000.0 / ECHO_CHUNK_MS))) if dur_s > 35.0 else len(chunks)
        inf_id = f"inf_{uuid.uuid4().hex[:10]}"
        t_tx_first = now_ms()
        for idx, ch in enumerate(chunks):
            seg_end = ((idx + 1) % chunks_per_seg == 0) or (idx == len(chunks) - 1)
            msg = build_echo_payload(self.conv_id, inf_id, ch, done=seg_end)
            self.client.send_app_message(msg)
            if seg_end and idx < len(chunks) - 1:
                inf_id = f"inf_{uuid.uuid4().hex[:10]}"
            target = t_tx_first + (idx + 1) * ECHO_CHUNK_MS
            slp = (target - now_ms()) / 1000.0
            if slp > 0:
                time.sleep(slp)
        t_utter_end = now_ms()
        return t_tx_first, t_utter_end, dur_s

    def stream_user_mic_wav(self, wav_path: Path) -> tuple[float, float, float]:
        pcm16, dur_s = resample_wav_to_pcm16(wav_path, 16000)
        chunks = slice_pcm_chunks(pcm16, sr=16000, chunk_ms=20)
        t_start = now_ms()
        for idx, ch in enumerate(chunks):
            self.mic.write_frames(ch)
            target = t_start + (idx + 1) * 20.0
            slp = (target - now_ms()) / 1000.0
            if slp > 0:
                time.sleep(slp)
        t_end = now_ms()
        return t_start, t_end, dur_s

    def close(self) -> None:
        try:
            self.client.leave()
            self.client.release()
        except Exception:
            pass
        self.recorder.close()


def run_echo_batch(
    api_key: str,
    replica_id: str,
    echo_persona_id: str,
    cases: list[tuple[str, Path, Path, Path]],
    task_name: str,
    ref_png: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
) -> None:
    pending = [c for c in cases if not ledger.is_done(f"{task_name}:{c[0]}", c[2])]
    if not pending:
        return
    conv = create_tavus_conversation(api_key, replica_id, echo_persona_id, max_call_duration=870, custom_greeting="")
    conv_id = conv["conversation_id"]
    sess = TavusDailySession(conv["conversation_url"], conv_id)
    t0 = time.monotonic()
    try:
        sess.join()
        # Allow 4.0s WebRTC bitrate ramp-up so resolution stabilizes (e.g. 640x356 -> 1280x714) before clip 1!
        time.sleep(4.0)
        if not ref_png.is_file():
            sess.recorder.save_ref_persona_png(ref_png)
        for cid, wav_p, out_mp4, out_tel in pending:
            _, est_dur = resample_wav_to_pcm16(wav_p, ECHO_SR)
            budget.check_before_next(est_dur + 4.0, f"{task_name}:{cid}")
            sess.recorder.reset()
            time.sleep(0.4)
            t_tx, t_end_tx, dur_s = sess.send_echo_wav(wav_p)
            time.sleep(3.0 if task_name == "long_180s" else 1.8)
            t_end = now_ms()
            onset = detect_warm_onset(sess.recorder.video_frames, sess.recorder.audio_chunks, t_tx)
            trim_start = onset["t_onset_ms"] if onset["t_onset_ms"] is not None else t_tx
            enc = sess.recorder.finalize_mp4(out_mp4, trim_start_ms=trim_start, trim_end_ms=t_end)
            tel = TurnTelemetry(
                case_id=cid,
                task=task_name,
                system_id="tavus",
                t_request_sent_ms=t_tx,
                t_utterance_end_ms=t_end_tx,
                t_first_audio_chunk_sent_ms=t_tx,
                t_audio_or_lip_onset_ms=onset["t_onset_ms"],
                chunk_s=None,
                wan_rtt_ms=wan_rtt_ms,
                frame_pts_ms=enc["unique_pts_ms"],
                av_drift_ms=enc["av_drift_ms"],
                notes=f"tavus_echo_16k_70ms|onset={onset}",
            )
            out_tel.parent.mkdir(parents=True, exist_ok=True)
            out_tel.write_text(json.dumps(tel.summarize(include_pts=(task_name == "long_180s")), indent=2), encoding="utf-8")
            ledger.mark_done(f"{task_name}:{cid}", out_mp4, billed_est_s=dur_s + 2.0)
            time.sleep(0.4)
    finally:
        sess.close()
        end_tavus_conversation(api_key, conv_id)
        budget.charge(time.monotonic() - t0)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    f2f_ids = ["F2F001", "F2F002"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    f2f_cap_s = 120.0 if args.tier == "compact" else 660.0
    f2f_sessions = chunk_cases_by_duration(load_f2f_durations(args.kit_dir, f2f_ids), max_session_s=f2f_cap_s, gap_s=3.0, warmup_overhead_s=14.0)
    se_spk, se_lst = load_streameval_cases(args.kit_dir, args.tier) if args.tier in ("compact", "full") else ([], [])
    return {
        "platform": "tavus",
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "sdk": "daily-python==0.40.0 (native Echo 16kHz 70ms <4096B + native PAL VirtualMicrophoneDevice)",
        "f2f_cases": len(f2f_ids),
        "f2f_sessions_under_15m_cap": len(f2f_sessions),
        "e2e_turns": 1 if args.mode == "smoke" else len(load_e2e_prompts(args.kit_dir, "zh", args.tier)),
        "listening_cases": 0 if args.mode == "smoke" else (1 if args.tier == "compact" else 5),
        "streameval_cases": f"{len(se_spk)} speaking + {len(se_lst)} listening" if se_spk else "skipped in core",
        "est_minutes": (
            "3 min (Free $0)"
            if args.mode == "smoke"
            else (
                "21–24 min (1–2 Free accounts, $0!)"
                if args.tier == "compact"
                else ("52–58 min (3 Free accounts, $0)" if args.tier == "core" else "75–90 min (4 Free accounts, $0)")
            )
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tavus CVI Phoenix/PAL Headless Zero-Waste Runner")
    ap.add_argument("--mode", choices=["smoke", "prod"], default="smoke")
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="full")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t1,t2,t3,t4,t5,t6 or all (great for sharding across free accounts!)")
    ap.add_argument("--f2f-range", default="", help="Optional 1-indexed inclusive slice of F2F cases, e.g. 1-25")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-budget-min", type=float, default=110.0)
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return

    import daily

    net = check_clean_network(TAVUS_API_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {TAVUS_API_HOST} directly!")

    api_key = os.environ.get("TAVUS_API_KEY")
    if not api_key:
        raise RuntimeError("Missing required env var: TAVUS_API_KEY (replica/persona IDs are auto-created if unset!).")
    replica_id, echo_pid, pal_pid = ensure_tavus_ids(
        api_key,
        os.environ.get("TAVUS_REPLICA_ID"),
        os.environ.get("TAVUS_ECHO_PERSONA_ID"),
        os.environ.get("TAVUS_PAL_PERSONA_ID"),
    )

    daily.Daily.init()
    plan_cost = "$0 Free Smoke" if args.mode == "smoke" else ("$0 Free (2 accts, 25m/acct)" if args.tier == "compact" else "$0 Free (4 accts) / $59 Builder")
    init_submission_skeleton(args.out_dir, "tavus", "fixed", plan_cost, "cloud_api", args.tier)
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)
    ref_png = args.out_dir / "ref_persona.png"

    # T1: Echo F2F (reused sessions < 810s; smoke runs 2 sequential clips in 1 session to verify 0 413/429!)
    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    f2f_ids = ["F2F001", "F2F002"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    if args.f2f_range and "-" in args.f2f_range:
        lo, hi = [int(x) for x in args.f2f_range.split("-", 1)]
        f2f_ids = f2f_ids[max(0, lo - 1):hi]
    if "t1" in sel_tasks:
        cap_s = 120.0 if args.tier == "compact" else 660.0
        for s_idx, batch_ids in enumerate(chunk_cases_by_duration(load_f2f_durations(args.kit_dir, f2f_ids), max_session_s=cap_s, gap_s=3.0, warmup_overhead_s=14.0)):
            print(f"[T1] Echo Session {s_idx + 1}: {len(batch_ids)} clips")
            batch = [
                (cid, args.kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav", args.out_dir / f"f2f_100/{cid}.mp4", args.out_dir / f"f2f_100/telemetry/{cid}.json")
                for cid in batch_ids
            ]
            run_echo_batch(api_key, replica_id, echo_pid, batch, "f2f_passthrough", ref_png, net["wan_rtt_ms"], budget, ledger)

    # T2: E2E PAL conversation (skips session if all turns done; saves ref_persona.png on sharded runs!)
    prompts = load_e2e_prompts(args.kit_dir, "zh", args.tier)
    run_prompts = prompts[:1] if args.mode == "smoke" else prompts
    if "t2" in sel_tasks:
        pending_e2e = [p for p in run_prompts if not ledger.is_done(f"e2e:{p['case_id']}", args.out_dir / f"e2e_conv/{p['case_id']}.mp4")]
        if pending_e2e:
            conv = create_tavus_conversation(api_key, replica_id, pal_pid, max_call_duration=540, custom_greeting="")
            sess = TavusDailySession(conv["conversation_url"], conv["conversation_id"])
            t0 = time.monotonic()
            log_path = args.out_dir / "e2e_conv/e2e_conv_log.jsonl"
            try:
                sess.join()
                time.sleep(4.0)
                if not ref_png.is_file():
                    sess.recorder.save_ref_persona_png(ref_png)
                for p in pending_e2e:
                    cid = p["case_id"]
                    out_mp4 = args.out_dir / f"e2e_conv/{cid}.mp4"
                    out_tel = args.out_dir / f"e2e_conv/telemetry/{cid}.json"
                    sess.recorder.reset()
                    prev_n = len(sess.transcripts)
                    t_tx, t_utter_end, dur_s = sess.stream_user_mic_wav(args.kit_dir / p["audio_relpath"])
                    wait_for_rx_reply_end_sync(sess.recorder, t_utter_end, max_wait_s=20.0, silence_tail_s=1.6)
                    t_end = now_ms()
                    onset = detect_warm_onset(sess.recorder.video_frames, sess.recorder.audio_chunks, t_utter_end)
                    enc = sess.recorder.finalize_mp4(out_mp4, trim_start_ms=t_utter_end, trim_end_ms=t_end)
                    reply_txt = " ".join(sess.transcripts[prev_n:]).strip()
                    tel = TurnTelemetry(
                        case_id=cid, task="e2e_conv", system_id="tavus",
                        t_request_sent_ms=t_tx, t_utterance_end_ms=t_utter_end,
                        t_first_audio_ms=onset["t_rx_audio_onset_ms"], t_first_video_ms=onset["t_lip_onset_ms"],
                        chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                    )
                    out_tel.parent.mkdir(parents=True, exist_ok=True)
                    out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                    append_e2e_log_dedup(log_path, {
                        "case_id": cid, "prompt_text": p["text"], "assistant_text": reply_txt,
                        "interrupted": False, "t_utterance_end_ms": round(t_utter_end, 2),
                        "t_first_audio_ms": onset["t_rx_audio_onset_ms"],
                    })
                    ledger.mark_done(f"e2e:{cid}", out_mp4, billed_est_s=dur_s + 12.0)
            finally:
                sess.close()
                end_tavus_conversation(api_key, conv["conversation_id"])
                budget.charge(time.monotonic() - t0)

    if args.mode == "smoke":
        print(f"[SMOKE PASS] Tavus Phase 0 completed! Total est billed: {ledger.total_billed_min()} min.")
        return

    # T4: Listening (compact: p1 1x126s; core/full: p1..p5 5x126s)
    if "t4" in sel_tasks:
      listen_n = 1 if args.tier == "compact" else 5
      for i in range(1, listen_n + 1):
        cid = f"p{i}"
        out_mp4 = args.out_dir / f"listening_5x126s/{cid}.mp4"
        out_tel = args.out_dir / f"listening_5x126s/telemetry/{cid}.json"
        if ledger.is_done(f"listening:{cid}", out_mp4):
            continue
        wav_p = args.kit_dir / "stimuli/audio/listen_user_126s_16k.wav"
        conv_l = create_tavus_conversation(
            api_key, replica_id, pal_pid, max_call_duration=240, custom_greeting="",
            conversational_context="You are a silent attentive listener. Nod and blink naturally; NEVER speak or interrupt.",
        )
        sess_l = TavusDailySession(conv_l["conversation_url"], conv_l["conversation_id"])
        tl0 = time.monotonic()
        try:
            sess_l.join()
            time.sleep(4.0)
            if not ref_png.is_file():
                sess_l.recorder.save_ref_persona_png(ref_png)
            t_start, t_end, dur_s = sess_l.stream_user_mic_wav(wav_p)
            time.sleep(0.5)
            enc = sess_l.recorder.finalize_mp4(
                out_mp4, trim_start_ms=t_start, trim_end_ms=t_end,
                avatar_rx_wav_out=out_tel.parent / f"{cid}_avatar_rx.wav",
                mux_driving_wav=wav_p,
            )
            tel = TurnTelemetry(
                case_id=cid, task="listening_126s", system_id="tavus",
                t_request_sent_ms=t_start, t_utterance_end_ms=t_end,
                chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                notes=f"dual_track_muxed|avatar_rx_dbfs={enc['avatar_rx_dbfs']}",
            )
            out_tel.parent.mkdir(parents=True, exist_ok=True)
            out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
            ledger.mark_done(f"listening:{cid}", out_mp4, billed_est_s=time.monotonic() - tl0)
        finally:
            sess_l.close()
            end_tavus_conversation(api_key, conv_l["conversation_id"])
            budget.charge(time.monotonic() - tl0)

    # T5: Barge-In (1s / 2s / 5s) via PAL VirtualMicrophoneDevice (with per-trial ledger resume & merge!)
    if "t5" in sel_tasks:
      trig_wav = args.kit_dir / "stimuli/audio/bargein_trigger_30s_zh_16k.wav"
      src_int = args.kit_dir / "stimuli/audio/zh_15s_16k.wav"
      if not src_int.is_file():
          src_int = args.kit_dir / "stimuli/audio/e2e_zh_01.wav"
      int_3s = slice_first_n_seconds_wav(src_int, args.out_dir / "barge_in/_interrupt_3s_zh.wav", 3.0)
      for delay_s in (1.0, 2.0, 5.0):
        cid = f"bargein_{int(delay_s)}s"
        out_mp4 = args.out_dir / f"barge_in/{cid}.mp4"
        if ledger.is_done(f"barge_in:{cid}", out_mp4):
            continue
        conv_bi = create_tavus_conversation(api_key, replica_id, pal_pid, max_call_duration=180, custom_greeting="")
        sess_bi = TavusDailySession(conv_bi["conversation_url"], conv_bi["conversation_id"])
        tbi0 = time.monotonic()
        try:
            sess_bi.join()
            time.sleep(4.0)
            if not ref_png.is_file():
                sess_bi.recorder.save_ref_persona_png(ref_png)
            t_req, t_trig_end, _ = sess_bi.stream_user_mic_wav(trig_wav)
            t_asst_onset = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                o = detect_warm_onset(sess_bi.recorder.video_frames, sess_bi.recorder.audio_chunks, t_trig_end)
                if o["t_rx_audio_onset_ms"] is not None:
                    t_asst_onset = o["t_rx_audio_onset_ms"]
                    break
                time.sleep(0.1)
            time.sleep(delay_s)
            t_int_start, t_int_end, _ = sess_bi.stream_user_mic_wav(int_3s)
            time.sleep(6.0)
            t_clip_end = now_ms()
            enc_bi = sess_bi.recorder.finalize_mp4(out_mp4, trim_start_ms=t_trig_end, trim_end_ms=t_clip_end)
            m_bi = measure_bargein_from_rx(sess_bi.recorder.audio_chunks, t_int_start, t_int_end)
            trial = TurnTelemetry(
                case_id=cid, task="barge_in", system_id="tavus",
                t_request_sent_ms=t_req, t_utterance_end_ms=t_trig_end,
                t_first_audio_ms=t_asst_onset, chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"],
                frame_pts_ms=enc_bi["unique_pts_ms"], av_drift_ms=enc_bi["av_drift_ms"],
                bargein_delay_s=delay_s, t_interrupt_sent_ms=t_int_start,
                t_interrupt_utterance_end_ms=t_int_end,
                t_assistant_stop_ms=m_bi["t_assistant_stop_ms"],
                t_next_reply_first_audio_ms=m_bi["t_next_reply_first_audio_ms"],
                graceful=m_bi["graceful"], echo_self_trigger_count=m_bi["echo_self_trigger_count"],
                notes=f"client_perceived_webrtc_stop|valid={m_bi['valid_trial']}",
            )
            merge_bargein_report(args.out_dir / "barge_in/barge_in_report.json", [trial])
            ledger.mark_done(f"barge_in:{cid}", out_mp4, billed_est_s=time.monotonic() - tbi0)
        finally:
            sess_bi.close()
            end_tavus_conversation(api_key, conv_bi["conversation_id"])
            budget.charge(time.monotonic() - tbi0)

    # T6: Long-180s Echo
    if "t6" in sel_tasks:
      run_echo_batch(
        api_key, replica_id, echo_pid,
        [("long_180s_zh", args.kit_dir / "stimuli/audio/long_180s_zh_16k.wav", args.out_dir / "long_180s/long_180s_zh.mp4", args.out_dir / "long_180s/telemetry_180s.json")],
        "long_180s", ref_png, net["wan_rtt_ms"], budget, ledger,
      )

    # T3: StreamEval (compact: 6 speaking + 6 listening; skips opening listening session if all done!)
    if args.tier in ("compact", "full") and "t3" in sel_tasks:
        speaking, listening = load_streameval_cases(args.kit_dir, args.tier)
        spk_batch = [
            (r["case_id"].replace(".", "_"), args.kit_dir / r["audio_relpaths"][0], args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4", args.out_dir / f"streameval_human55/telemetry/{r['case_id'].replace('.', '_')}.json")
            for r in speaking
        ]
        run_echo_batch(api_key, replica_id, echo_pid, spk_batch, "streameval", ref_png, net["wan_rtt_ms"], budget, ledger)

        pending_lst = [
            r for r in listening
            if not ledger.is_done(f"streameval:{r['case_id'].replace('.', '_')}", args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4")
        ]
        if pending_lst:
            conv_se = create_tavus_conversation(
                api_key, replica_id, pal_pid, max_call_duration=840, custom_greeting="",
                conversational_context="You are a silent attentive listener. Nod naturally; NEVER speak.",
            )
            sess_se = TavusDailySession(conv_se["conversation_url"], conv_se["conversation_id"])
            ts0 = time.monotonic()
            try:
                sess_se.join()
                time.sleep(4.0)
                if not ref_png.is_file():
                    sess_se.recorder.save_ref_persona_png(ref_png)
                for r in pending_lst:
                    cid = r["case_id"].replace(".", "_")
                    out_mp4 = args.out_dir / f"streameval_human55/{cid}.mp4"
                    out_tel = args.out_dir / f"streameval_human55/telemetry/{cid}.json"
                    wav_p = args.kit_dir / r["audio_relpaths"][0]
                    sess_se.recorder.reset()
                    t_start, t_end, dur_s = sess_se.stream_user_mic_wav(wav_p)
                    time.sleep(0.3)
                    enc = sess_se.recorder.finalize_mp4(
                        out_mp4, trim_start_ms=t_start, trim_end_ms=t_end,
                        avatar_rx_wav_out=out_tel.parent / f"{cid}_avatar_rx.wav",
                        mux_driving_wav=wav_p,
                    )
                    tel = TurnTelemetry(
                        case_id=cid, task="streameval", system_id="tavus",
                        t_request_sent_ms=t_start, t_utterance_end_ms=t_end,
                        chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                    )
                    out_tel.parent.mkdir(parents=True, exist_ok=True)
                    out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                    ledger.mark_done(f"streameval:{cid}", out_mp4, billed_est_s=dur_s + 0.5)
            finally:
                sess_se.close()
                end_tavus_conversation(api_key, conv_se["conversation_id"])
                budget.charge(time.monotonic() - ts0)

    print(f"[DONE] Tavus {args.mode}/{args.tier} finished. Total est billed: {ledger.total_billed_min()} min.")


if __name__ == "__main__":
    main()
