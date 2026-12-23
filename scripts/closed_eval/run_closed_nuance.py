#!/usr/bin/env python3
"""
Nuance Labs (Nuplex 1.0) Zero-Waste Headless Evaluation Runner (v1.0)
=====================================================================
Strictly EN-only full-stack E2E platform (`eval_scope="closed_e2e_only"`, `language_mode="en_only_platform"`):
  - Auth & Room Flow:
      1) POST /v1/session-tokens -> session token
      2) POST /v1/conversation   -> conversation_id (with EN persona Mira/Emma/Nora)
      3) Long-poll GET /v1/conversation/{id}/events (~30s) -> livekit_url + livekit_token
      4) Connect via `livekit.rtc.Room`, publish virtual user-mic `AudioSource` (16kHz),
         record remote RGB24 VideoStream + AudioStream
      5) Fetch GET /v1/conversation/{id}/transcript -> exact LLM transcript for WER
  - Skips F2F-100 & StreamEval-55 (no passthrough; Sync-C/D & Face ID^r scored on T2 e2e_conv!)
  - T4 listening_5x126s: uses frozen `listen_user_126s_en_16k.wav`, cycling across available
    stock personas (Mira/Emma/Nora) for 5 independent 126 s runs -> `p1..p5.mp4` (dual-track muxed!)
  - T6 long_180s_en.mp4: injects 4 frozen spaced EN storytelling prompts (`long_180s_en_prompt_01..04.wav`)
    every ~45s inside ONE continuous >= 185 s session!

Usage:
  export NUANCE_API_KEY=nk_...
  # Phase 0 ($0.05 EN smoke after confirming self-serve nk_ key issuance):
  python3 scripts/closed_eval/run_closed_nuance.py --mode smoke --kit-dir . --out-dir ./submissions/nuance_smoke
  # Phase 1 ($10 Prepaid -> 35-42 min out of 100 min @ $0.10/min):
  python3 scripts/closed_eval/run_closed_nuance.py --mode prod --kit-dir . --out-dir ./submissions/nuance
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_recorder import (  # noqa: E402
    BudgetGuard,
    CheckpointLedger,
    MediaStreamRecorder,
    TurnTelemetry,
    check_clean_network,
    detect_warm_onset,
    init_submission_skeleton,
    load_e2e_prompts,
    measure_bargein_from_rx,
    now_ms,
    resample_wav_to_pcm16,
    slice_first_n_seconds_wav,
    slice_pcm_chunks,
    write_bargein_report,
)

NUANCE_API_HOST = "api.nuancelabs.ai"
NUANCE_API_BASE = "https://api.nuancelabs.ai/v1"
DEFAULT_PERSONAS = ["mira", "emma", "nora"]
MIC_SR = 16000


async def open_nuance_conversation(
    api_key: str,
    persona: str,
    instructions: str,
    poll_timeout_s: float = 45.0,
) -> tuple[str, str, str]:
    """POST /session-tokens -> POST /conversation -> long-poll GET /conversation/{id}/events for LiveKit creds."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with aiohttp.ClientSession() as http:
        async with http.post(f"{NUANCE_API_BASE}/session-tokens", headers=headers, json={}) as r1:
            t1 = await r1.text()
            if not r1.ok:
                raise RuntimeError(f"Nuance /session-tokens failed ({r1.status}): {t1[:300]}")
            sess_tok = json.loads(t1).get("token") or json.loads(t1).get("session_token")

        h2 = {"Authorization": f"Bearer {sess_tok or api_key}", "Content-Type": "application/json"}
        async with http.post(
            f"{NUANCE_API_BASE}/conversation",
            headers=h2,
            json={"persona": persona, "instructions": instructions},
        ) as r2:
            t2 = await r2.text()
            if not r2.ok:
                raise RuntimeError(f"Nuance /conversation failed ({r2.status}): {t2[:300]}")
            d2 = json.loads(t2)
            conv_id = str(d2.get("conversation_id") or d2.get("id"))

        # Long-poll /conversation/{id}/events until livekit_url + livekit_token arrive
        deadline = time.monotonic() + poll_timeout_s
        while time.monotonic() < deadline:
            async with http.get(f"{NUANCE_API_BASE}/conversation/{conv_id}/events", headers=h2) as r3:
                t3 = await r3.text()
                if r3.ok and t3.strip():
                    ev = json.loads(t3)
                    lk_url = ev.get("livekit_url") or (ev.get("data") or {}).get("livekit_url")
                    lk_tok = ev.get("livekit_token") or (ev.get("token") or (ev.get("data") or {}).get("livekit_token"))
                    if lk_url and lk_tok:
                        return conv_id, str(lk_url), str(lk_tok)
            await asyncio.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for Nuance LiveKit credentials for conversation {conv_id}")


async def fetch_nuance_transcript(api_key: str, conv_id: str) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}"}
    async with aiohttp.ClientSession() as http:
        async with http.get(f"{NUANCE_API_BASE}/conversation/{conv_id}/transcript", headers=headers) as r:
            if not r.ok:
                return []
            d = await r.json()
            return d if isinstance(d, list) else list(d.get("messages") or d.get("transcript") or [])


async def stream_pcm_to_livekit_mic(source: Any, wav_path: Path) -> tuple[float, float, float]:
    from livekit import rtc

    pcm16, dur_s = resample_wav_to_pcm16(wav_path, MIC_SR)
    frame_samples = int(MIC_SR * 0.020)
    chunks = slice_pcm_chunks(pcm16, sr=MIC_SR, chunk_ms=20)
    t_start = now_ms()
    for i, ch in enumerate(chunks):
        if len(ch) < frame_samples * 2:
            ch = ch + b"\x00" * (frame_samples * 2 - len(ch))
        await source.capture_frame(rtc.AudioFrame(data=ch, sample_rate=MIC_SR, num_channels=1, samples_per_channel=frame_samples))
        target = t_start + (i + 1) * 20.0
        slp = (target - now_ms()) / 1000.0
        if slp > 0:
            await asyncio.sleep(slp)
    t_end = now_ms()
    return t_start, t_end, dur_s


async def run_nuance_room(
    api_key: str,
    persona: str,
    instructions: str,
    ref_png: Path,
    body_coro: Any,
) -> tuple[str, float]:
    from livekit import rtc

    conv_id, lk_url, lk_tok = await open_nuance_conversation(api_key, persona, instructions)
    room = rtc.Room()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
    stop_evt = asyncio.Event()
    track_tasks: list[asyncio.Task[Any]] = []
    video_ready = asyncio.Event()

    async def _drain_video(track: rtc.Track) -> None:
        async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24):
            if stop_evt.is_set():
                break
            b = ev.frame
            recorder.push_video_frame(np.frombuffer(b.data, dtype=np.uint8).reshape((b.height, b.width, 3)), ts_ms=now_ms())
            video_ready.set()

    async def _drain_audio(track: rtc.Track) -> None:
        async for ev in rtc.AudioStream(track, sample_rate=24000, num_channels=1):
            if stop_evt.is_set():
                break
            recorder.push_audio_chunk(bytes(ev.frame.data), sr=ev.frame.sample_rate, ts_ms=now_ms())

    @room.on("track_subscribed")
    def _on_sub(track: rtc.Track, pub: Any, participant: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            track_tasks.append(asyncio.create_task(_drain_video(track)))
        elif track.kind == rtc.TrackKind.KIND_AUDIO:
            track_tasks.append(asyncio.create_task(_drain_audio(track)))

    t0 = time.monotonic()
    await room.connect(lk_url, lk_tok)
    mic_source = rtc.AudioSource(MIC_SR, 1)
    mic_track = rtc.LocalAudioTrack.create_audio_track("user_mic", mic_source)
    await room.local_participant.publish_track(
        mic_track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )

    try:
        await asyncio.wait_for(video_ready.wait(), timeout=25.0)
        await asyncio.sleep(1.5)
        if not ref_png.is_file():
            recorder.save_ref_persona_png(ref_png)
        await body_coro(recorder, mic_source, conv_id)
    finally:
        stop_evt.set()
        for t in track_tasks:
            t.cancel()
        await asyncio.gather(*track_tasks, return_exceptions=True)
        await room.disconnect()
    return conv_id, time.monotonic() - t0


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "platform": "nuance",
        "eval_scope": "closed_e2e_only",
        "language_mode": "en_only_platform",
        "avatar_mode": "fixed",
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "f2f_and_streameval": "N/A (no passthrough; Sync-C/D & Face ID^r scored on T2 e2e_conv!)",
        "t2_e2e_conv_en": "1 turn (~0.5m)" if args.mode == "smoke" else ("6 EN prompts (~2-3m)" if args.tier == "compact" else "10 EN prompts (~10-12m)"),
        "t4_listening_en": "skipped in smoke" if args.mode == "smoke" else ("1x126s EN (2.2m)" if args.tier == "compact" else "5x126s cycling stock personas Mira/Emma/Nora (12-13m)"),
        "t6_long_180s_en": "skipped in smoke" if args.mode == "smoke" else "4 spaced EN storytelling prompts every ~45s -> long_180s_en.mp4 (3.5-4m)",
        "est_cost": "$0.05 (smoke)" if args.mode == "smoke" else ("~$1.20 out of $10 min Prepaid (11-13 min)" if args.tier == "compact" else "$3.50–$4.20 out of $10 min Prepaid (35–42 min)"),
    }


async def async_main(args: argparse.Namespace) -> None:
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return

    net = check_clean_network(NUANCE_API_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {NUANCE_API_HOST} directly!")

    api_key = os.environ.get("NUANCE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing NUANCE_API_KEY env var (verify instant self-serve nk_ issuance on platform.nuancelabs.ai first!).")

    init_submission_skeleton(
        args.out_dir, "nuance", "fixed",
        "$0.10/min Prepaid ($10 min)" if args.mode == "prod" else "$0.05 Smoke",
        "cloud_api", args.tier,
    )
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)
    ref_png = args.out_dir / "ref_persona.png"
    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    prompts = load_e2e_prompts(args.kit_dir, "en", args.tier)
    run_prompts = prompts[:1] if args.mode == "smoke" else prompts

    # T2: EN E2E Conversation (also feeds Sync-C/D & Face ID^r!)
    if "t2" in sel_tasks:
        log_path = args.out_dir / "e2e_conv/e2e_conv_log.jsonl"
        turn_records: list[dict[str, Any]] = []

        async def _e2e_body(recorder: MediaStreamRecorder, mic_source: Any, conv_id: str) -> None:
            for p in run_prompts:
                cid = p["case_id"]
                out_mp4 = args.out_dir / f"e2e_conv/{cid}.mp4"
                out_tel = args.out_dir / f"e2e_conv/telemetry/{cid}.json"
                if ledger.is_done(f"e2e:{cid}", out_mp4):
                    continue
                recorder.reset()
                t_tx, t_utter_end, dur_s = await stream_pcm_to_livekit_mic(mic_source, args.kit_dir / p["audio_relpath"])
                await asyncio.sleep(10.0)
                t_end = now_ms()
                onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_utter_end)
                enc = recorder.finalize_mp4(out_mp4, trim_start_ms=t_utter_end, trim_end_ms=t_end)
                tel = TurnTelemetry(
                    case_id=cid, task="e2e_conv", system_id="nuance",
                    t_request_sent_ms=t_tx, t_utterance_end_ms=t_utter_end,
                    t_first_audio_ms=onset["t_rx_audio_onset_ms"], t_first_video_ms=onset["t_lip_onset_ms"],
                    chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                )
                out_tel.parent.mkdir(parents=True, exist_ok=True)
                out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                turn_records.append({"case_id": cid, "prompt_text": p["text"], "t_utterance_end_ms": round(t_utter_end, 2), "t_first_audio_ms": onset["t_rx_audio_onset_ms"]})
                ledger.mark_done(f"e2e:{cid}", out_mp4, billed_est_s=dur_s + 10.0)

        conv_id, elapsed = await run_nuance_room(
            api_key, DEFAULT_PERSONAS[0],
            "You are a warm, natural English-speaking assistant. Reply concisely in 2-3 clear sentences.",
            ref_png, _e2e_body,
        )
        budget.charge(elapsed)
        transcript = await fetch_nuance_transcript(api_key, conv_id)
        asst_msgs = [str(m.get("content") or m.get("text") or "") for m in transcript if str(m.get("role", "")).lower() in ("assistant", "agent", "avatar")]
        with open(log_path, "a", encoding="utf-8") as lf:
            for i, rec in enumerate(turn_records):
                rec["assistant_text"] = asst_msgs[i] if i < len(asst_msgs) else ""
                rec["interrupted"] = False
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if args.mode == "smoke":
            print(f"[SMOKE PASS] Nuance EN closed-loop verified (conv_id={conv_id}, transcript_msgs={len(asst_msgs)}).")
            return
    elif args.mode == "smoke":
        return

    # T4: Listening EN (compact: p1 1x126s; full: p1..p5 5x126s)
    if "t4" in sel_tasks:
        listen_wav = args.kit_dir / "stimuli/audio/listen_user_126s_en_16k.wav"
        listen_n = 1 if args.tier == "compact" else 5
        for i in range(1, listen_n + 1):
            cid = f"p{i}"
            out_mp4 = args.out_dir / f"listening_5x126s/{cid}.mp4"
            out_tel = args.out_dir / f"listening_5x126s/telemetry/{cid}.json"
            if ledger.is_done(f"listening:{cid}", out_mp4):
                continue
            persona_i = DEFAULT_PERSONAS[(i - 1) % len(DEFAULT_PERSONAS)]

            async def _listen_body(recorder: MediaStreamRecorder, mic_source: Any, _cid: str) -> None:
                t_start, t_end, _ = await stream_pcm_to_livekit_mic(mic_source, listen_wav)
                await asyncio.sleep(0.5)
                enc = recorder.finalize_mp4(
                    out_mp4, trim_start_ms=t_start, trim_end_ms=t_end,
                    avatar_rx_wav_out=out_tel.parent / f"{cid}_avatar_rx.wav",
                    mux_driving_wav=listen_wav,
                )
                tel = TurnTelemetry(
                    case_id=cid, task="listening_126s", system_id="nuance",
                    t_request_sent_ms=t_start, t_utterance_end_ms=t_end,
                    chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                    notes=f"persona={persona_i}|dual_track_muxed|avatar_rx_dbfs={enc['avatar_rx_dbfs']}",
                )
                out_tel.parent.mkdir(parents=True, exist_ok=True)
                out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                ledger.mark_done(f"listening:{cid}", out_mp4, billed_est_s=130.0)

            _, el = await run_nuance_room(
                api_key, persona_i,
                "You are a silent, attentive English listener. Nod, blink, and react naturally; NEVER speak or interrupt.",
                ref_png, _listen_body,
            )
            budget.charge(el)

    # T5: Barge-In EN (1s / 2s / 5s)
    if "t5" in sel_tasks:
        bi_trials: list[TurnTelemetry] = []
        trig_wav = args.kit_dir / "stimuli/audio/bargein_trigger_30s_en_16k.wav"
        src_int = args.kit_dir / "stimuli/audio/en_15s_16k.wav"
        if not src_int.is_file():
            src_int = args.kit_dir / "stimuli/audio/e2e_en_01.wav"
        int_3s = slice_first_n_seconds_wav(src_int, args.out_dir / "barge_in/_interrupt_3s_en.wav", 3.0)
        for delay_s in (1.0, 2.0, 5.0):
            cid = f"bargein_{int(delay_s)}s"
            out_mp4 = args.out_dir / f"barge_in/{cid}.mp4"
            trial_box: list[TurnTelemetry] = []

            async def _bi_body(recorder: MediaStreamRecorder, mic_source: Any, _cid: str) -> None:
                t_req, t_trig_end, _ = await stream_pcm_to_livekit_mic(mic_source, trig_wav)
                t_asst_onset = None
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    o = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_trig_end)
                    if o["t_rx_audio_onset_ms"] is not None:
                        t_asst_onset = o["t_rx_audio_onset_ms"]
                        break
                    await asyncio.sleep(0.1)
                await asyncio.sleep(delay_s)
                t_int_start, t_int_end, _ = await stream_pcm_to_livekit_mic(mic_source, int_3s)
                await asyncio.sleep(6.0)
                t_clip_end = now_ms()
                enc_bi = recorder.finalize_mp4(out_mp4, trim_start_ms=t_trig_end, trim_end_ms=t_clip_end)
                m_bi = measure_bargein_from_rx(recorder.audio_chunks, t_int_start, t_int_end)
                trial_box.append(TurnTelemetry(
                    case_id=cid, task="barge_in", system_id="nuance",
                    t_request_sent_ms=t_req, t_utterance_end_ms=t_trig_end,
                    t_first_audio_ms=t_asst_onset, chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"],
                    frame_pts_ms=enc_bi["unique_pts_ms"], av_drift_ms=enc_bi["av_drift_ms"],
                    bargein_delay_s=delay_s, t_interrupt_sent_ms=t_int_start,
                    t_interrupt_utterance_end_ms=t_int_end,
                    t_assistant_stop_ms=m_bi["t_assistant_stop_ms"],
                    t_next_reply_first_audio_ms=m_bi["t_next_reply_first_audio_ms"],
                    graceful=m_bi["graceful"], echo_self_trigger_count=m_bi["echo_self_trigger_count"],
                    notes="client_perceived_webrtc_stop|en_only",
                ))

            _, el = await run_nuance_room(
                api_key, DEFAULT_PERSONAS[0],
                "You are a knowledgeable English speaker. Answer in detail and stop immediately when the user interrupts.",
                ref_png, _bi_body,
            )
            budget.charge(el)
            if trial_box:
                bi_trials.append(trial_box[0])
                ledger.mark_done(f"barge_in:{cid}", out_mp4, billed_est_s=el)
        write_bargein_report(args.out_dir / "barge_in/barge_in_report.json", bi_trials)

    # T6: Long-180s EN (4 spaced EN storytelling prompts every ~45s in ONE continuous >=185s session!)
    if "t6" in sel_tasks:
        l_out = args.out_dir / "long_180s/long_180s_en.mp4"
        l_tel = args.out_dir / "long_180s/telemetry_180s.json"
        if not ledger.is_done("long_180s:long_180s_en", l_out):
            async def _long_body(recorder: MediaStreamRecorder, mic_source: Any, _cid: str) -> None:
                t_start = now_ms()
                for idx in range(1, 5):
                    pwav = args.kit_dir / f"stimuli/audio/long_180s_en_prompt_0{idx}.wav"
                    await stream_pcm_to_livekit_mic(mic_source, pwav)
                    target_slot = t_start + idx * 46_500.0
                    slp = (target_slot - now_ms()) / 1000.0
                    if slp > 0:
                        await asyncio.sleep(slp)
                t_end = now_ms()
                enc = recorder.finalize_mp4(l_out, trim_start_ms=t_start, trim_end_ms=t_end)
                tel = TurnTelemetry(
                    case_id="long_180s_en", task="long_180s", system_id="nuance",
                    t_request_sent_ms=t_start, t_utterance_end_ms=t_end,
                    chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                    notes="nuance_4prompt_spaced_en_185s",
                )
                l_tel.parent.mkdir(parents=True, exist_ok=True)
                l_tel.write_text(json.dumps(tel.summarize(include_pts=True), indent=2), encoding="utf-8")
                ledger.mark_done("long_180s:long_180s_en", l_out, billed_est_s=190.0)

            _, el = await run_nuance_room(
                api_key, DEFAULT_PERSONAS[0],
                "You are a captivating English storyteller. When asked to continue a story, speak steadily with rich detail.",
                ref_png, _long_body,
            )
            budget.charge(el)

    print(f"[DONE] Nuance {args.mode}/{args.tier} finished. Total est billed: {ledger.total_billed_min()} min.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Nuance Labs Nuplex 1.0 EN-only Headless Zero-Waste Runner")
    ap.add_argument("--mode", choices=["smoke", "prod"], default="smoke")
    ap.add_argument("--tier", choices=["compact", "full"], default="full")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t2,t4,t5,t6 or all")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-budget-min", type=float, default=55.0)
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
