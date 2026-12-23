#!/usr/bin/env python3
"""
HeyGen LiveAvatar Zero-Waste Headless Evaluation Runner (v1.0)
==============================================================
Verified against LiveAvatar REST + WebSocket + LiveKit RTC spec:
  - 4 safe execution modes:
      1) `--mode sandbox`: `is_sandbox: true` (0 credits, ~1 min/call, Wayne stock avatar)
         -> Debug 100% of LITE WS (`agent.speak` 24kHz Base64 <= 1MB + `agent.speak_end`) + LiveKit recording!
      2) `--mode smoke`: spends <= 2 of 10 Free credits (1 live LITE clip + 1 live FULL zh clip)
      3) `--mode keepalive-gate`: Post-Essential 2-credit gate running ONE 130 s session with
         `session.keep_alive` every 45 s to prove default 120 s idle timeout is defeated BEFORE T4/T6!
      4) `--mode prod`: Full Essential ($99, 1,100 cr, 20-min cap) suite (~109-145 credits total!):
         * F2F-100 split into 3 LITE sessions (< 1,110s each, safely under 20-min cap)
         * StreamEval-55 batched into 2 sessions (1 LITE 24kHz native speaking ~3 cr + 1 FULL listening ~18 cr)
         * Lock avatar_mode + resolution consistently: Custom 720p OR Fixed 1080p!

Usage:
  export LIVEAVATAR_API_KEY=... LIVEAVATAR_AVATAR_ID=... LIVEAVATAR_CONTEXT_ID=...
  # Step 0a ($0 / 0 credits Sandbox debug):
  python3 scripts/closed_eval/run_closed_heygen.py --mode sandbox --kit-dir . --out-dir ./submissions/heygen_sandbox
  # Step 0b (Post-Essential 130s keep_alive survival gate — 2 credits):
  python3 scripts/closed_eval/run_closed_heygen.py --mode keepalive-gate --kit-dir . --out-dir ./submissions/heygen_ka
  # Step 1 (Paid Essential $99 — 109-145 credits out of 1,100):
  python3 scripts/closed_eval/run_closed_heygen.py --mode prod --tier full --avatar-mode custom --kit-dir . --out-dir ./submissions/heygen
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import websockets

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
    load_f2f_ids,
    load_streameval_cases,
    measure_bargein_from_rx,
    merge_bargein_report,
    now_ms,
    resample_wav_to_pcm16,
    slice_first_n_seconds_wav,
    slice_pcm_chunks,
)

LIVEAVATAR_HOST = "api.liveavatar.com"
LIVEAVATAR_BASE = "https://api.liveavatar.com/v1"
SANDBOX_WAYNE_AVATAR_ID = "dd73ea75-1218-4ef3-92ce-606d5f7fbc0a"
LITE_SR = 24000
LITE_MAX_B64_BYTES = 950_000  # Strictly under 1 MB WS frame cap!
KEEPALIVE_INTERVAL_S = 45.0


async def create_and_start_session(
    api_key: str,
    mode: str,  # "LITE" | "FULL"
    avatar_id: str,
    is_sandbox: bool = False,
    context_id: str | None = None,
    voice_id: str | None = None,
    language: str = "zh",
) -> tuple[str, dict[str, Any]]:
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json", "Accept": "application/json"}
    token_body: dict[str, Any] = {
        "mode": mode,
        "avatar_id": avatar_id,
        "is_sandbox": is_sandbox,
    }
    if mode == "FULL":
        persona: dict[str, Any] = {"language": language}
        if voice_id:
            persona["voice_id"] = voice_id
        if context_id:
            persona["context_id"] = context_id
        token_body["avatar_persona"] = persona

    async with aiohttp.ClientSession() as http:
        async with http.post(f"{LIVEAVATAR_BASE}/sessions/token", headers=headers, json=token_body) as r1:
            t1 = await r1.text()
            if not r1.ok:
                raise RuntimeError(f"LiveAvatar /sessions/token failed ({r1.status}): {t1[:300]}")
            d1 = json.loads(t1)
            session_token = (d1.get("data") or d1).get("session_token")
            if not session_token:
                raise RuntimeError(f"No session_token in response: {t1[:300]}")

        async with http.post(
            f"{LIVEAVATAR_BASE}/sessions/start",
            headers={"Authorization": f"Bearer {session_token}", "Accept": "application/json"},
        ) as r2:
            t2 = await r2.text()
            if not r2.ok:
                raise RuntimeError(f"LiveAvatar /sessions/start failed ({r2.status}): {t2[:300]}")
            d2 = json.loads(t2)
            return session_token, (d2.get("data") or d2)


async def stop_session(session_token: str, session_id: str) -> None:
    try:
        async with aiohttp.ClientSession() as http:
            await http.post(
                f"{LIVEAVATAR_BASE}/sessions/stop",
                headers={"Authorization": f"Bearer {session_token}", "Content-Type": "application/json"},
                json={"session_id": session_id},
            )
    except Exception:
        pass


async def _keepalive_loop(ws: Any, stop_evt: asyncio.Event) -> None:
    """Defeat HeyGen default 120s idle timeout by sending session.keep_alive every 45s."""
    while not stop_evt.is_set():
        try:
            await asyncio.wait_for(stop_evt.wait(), timeout=KEEPALIVE_INTERVAL_S)
            break
        except asyncio.TimeoutError:
            await ws.send(json.dumps({"type": "session.keep_alive", "event_id": uuid.uuid4().hex}))


async def run_lite_ws_batch(
    api_key: str,
    avatar_id: str,
    is_sandbox: bool,
    cases: list[tuple[str, Path, Path, Path]],
    task_name: str,
    ref_png: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    ledger_suffix: str = "",
    fast_warmup: bool = False,
) -> None:
    from livekit import rtc

    pending = [c for c in cases if not ledger.is_done(f"{task_name}:{c[0]}{ledger_suffix}", c[2])]
    if not pending:
        return

    session_token, start_data = await create_and_start_session(api_key, "LITE", avatar_id, is_sandbox=is_sandbox)
    session_id = start_data["session_id"]
    ws_url = start_data["ws_url"]
    lk_url = start_data["livekit_url"]
    lk_token = start_data["livekit_client_token"]

    room = rtc.Room()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=LITE_SR)
    stop_evt = asyncio.Event()
    track_tasks: list[asyncio.Task[Any]] = []
    video_ready = asyncio.Event()
    speak_started_ms: list[float] = []
    speak_ended_evt = asyncio.Event()

    async def _drain_video(track: rtc.Track) -> None:
        async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24):
            if stop_evt.is_set():
                break
            b = ev.frame
            recorder.push_video_frame(np.frombuffer(b.data, dtype=np.uint8).reshape((b.height, b.width, 3)), ts_ms=now_ms())
            video_ready.set()

    async def _drain_audio(track: rtc.Track) -> None:
        async for ev in rtc.AudioStream(track, sample_rate=LITE_SR, num_channels=1):
            if stop_evt.is_set():
                break
            recorder.push_audio_chunk(bytes(ev.frame.data), sr=ev.frame.sample_rate, ts_ms=now_ms())

    @room.on("track_subscribed")
    def _on_sub(track: rtc.Track, pub: Any, participant: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            track_tasks.append(asyncio.create_task(_drain_video(track)))
        elif track.kind == rtc.TrackKind.KIND_AUDIO:
            track_tasks.append(asyncio.create_task(_drain_audio(track)))

    t_sess_start = time.monotonic()
    await room.connect(lk_url, lk_token)
    try:
        async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
            async def _ws_reader() -> None:
                async for raw in ws:
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    if etype == "agent.speak_started":
                        speak_started_ms.append(now_ms())
                    elif etype == "agent.speak_ended":
                        speak_ended_evt.set()

            reader_task = asyncio.create_task(_ws_reader())
            ka_task = asyncio.create_task(_keepalive_loop(ws, stop_evt))

            await asyncio.wait_for(video_ready.wait(), timeout=25.0)
            await asyncio.sleep(0.4 if fast_warmup else 1.2)
            if not ref_png.is_file():
                recorder.save_ref_persona_png(ref_png)

            for cid, wav_p, out_mp4, out_tel in pending:
                pcm24, dur_s = resample_wav_to_pcm16(wav_p, LITE_SR)
                budget.check_before_next(dur_s + 5.0, f"{task_name}:{cid}")
                recorder.reset()
                speak_started_ms.clear()
                speak_ended_evt.clear()
                await asyncio.sleep(0.25 if fast_warmup else 0.4)

                # Chunk 24 kHz PCM into 500 ms Base64 slices (~32 KB << 1 MB WS limit)
                chunks = slice_pcm_chunks(pcm24, sr=LITE_SR, chunk_ms=500, max_b64_json_bytes=LITE_MAX_B64_BYTES)
                ev_id = uuid.uuid4().hex
                t_tx_first = now_ms()
                ws_pace = 0.025 if fast_warmup else 0.05
                for ch in chunks:
                    await ws.send(json.dumps({
                        "type": "agent.speak",
                        "event_id": ev_id,
                        "audio": base64.b64encode(ch).decode("ascii"),
                    }))
                    await asyncio.sleep(ws_pace)
                await ws.send(json.dumps({"type": "agent.speak_end", "event_id": ev_id}))
                t_utter_end = now_ms()

                try:
                    await asyncio.wait_for(speak_ended_evt.wait(), timeout=dur_s + 15.0)
                except asyncio.TimeoutError:
                    await asyncio.sleep(1.5)
                await asyncio.sleep(0.4 if fast_warmup else 0.6)
                t_end = now_ms()

                onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_tx_first)
                trim_start = onset["t_onset_ms"] if onset["t_onset_ms"] is not None else t_tx_first
                enc = recorder.finalize_mp4(out_mp4, trim_start_ms=trim_start, trim_end_ms=t_end)
                ws_started = round(speak_started_ms[0] - t_tx_first, 2) if speak_started_ms else None

                tel = TurnTelemetry(
                    case_id=cid,
                    task=task_name,
                    system_id="heygen",
                    t_request_sent_ms=t_tx_first,
                    t_utterance_end_ms=t_utter_end,
                    t_first_audio_chunk_sent_ms=t_tx_first,
                    t_audio_or_lip_onset_ms=onset["t_onset_ms"],
                    chunk_s=None,
                    wan_rtt_ms=wan_rtt_ms,
                    frame_pts_ms=enc["unique_pts_ms"],
                    av_drift_ms=enc["av_drift_ms"],
                    notes=f"heygen_lite_24k|sandbox={is_sandbox}|ws_speak_started_ms={ws_started}|onset={onset}",
                )
                out_tel.parent.mkdir(parents=True, exist_ok=True)
                out_tel.write_text(json.dumps(tel.summarize(include_pts=(task_name == "long_180s")), indent=2), encoding="utf-8")
                ledger.mark_done(f"{task_name}:{cid}{ledger_suffix}", out_mp4, billed_est_s=0.0 if is_sandbox else dur_s + 2.0)

            stop_evt.set()
            reader_task.cancel()
            ka_task.cancel()
            await asyncio.gather(reader_task, ka_task, return_exceptions=True)
    finally:
        stop_evt.set()
        for t in track_tasks:
            t.cancel()
        await asyncio.gather(*track_tasks, return_exceptions=True)
        await room.disconnect()
        await stop_session(session_token, session_id)
        recorder.close()
        if not is_sandbox:
            budget.charge(time.monotonic() - t_sess_start)


async def ensure_default_public_avatar(api_key: str, prefer_wayne: bool = True) -> str:
    """Auto-select a consistent public avatar (prefers Wayne so Sandbox & LIVE share 100% identical identity!)."""
    headers = {"X-API-KEY": api_key, "Accept": "application/json"}
    async with aiohttp.ClientSession() as http:
        async with http.get(f"{LIVEAVATAR_BASE}/avatars/public?page_size=50", headers=headers) as r:
            txt = await r.text()
            if not r.ok:
                raise RuntimeError(f"LiveAvatar GET /avatars/public failed ({r.status}): {txt[:250]}")
            d = json.loads(txt)
            items = d.get("data", d)
            if isinstance(items, dict):
                items = items.get("results") or items.get("avatars") or []
            if not items:
                raise RuntimeError("No public avatars returned by LiveAvatar /avatars/public.")
            pick = None
            if prefer_wayne:
                pick = next((x for x in items if str(x.get("id") or x.get("avatar_id")) == SANDBOX_WAYNE_AVATAR_ID), None)
            if not pick:
                pick = next((x for x in items if "ann therapist" in str(x.get("name", "")).lower() and str(x.get("status", "")).upper() == "ACTIVE"), None)
            if not pick:
                pick = next((x for x in items if str(x.get("status", "")).upper() == "ACTIVE"), items[0])
            av_id = str(pick.get("id") or pick.get("avatar_id"))
            print(f"[HEYGEN] Auto-selected public avatar: {pick.get('name')} ({av_id})", flush=True)
            return av_id


async def ensure_named_context(api_key: str, name: str, prompt: str) -> str | None:
    """Create or reuse a named LiveAvatar context on Free/Paid plans (verified 200 OK on Free!)."""
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json", "Accept": "application/json"}
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{LIVEAVATAR_BASE}/contexts?page_size=50", headers=headers) as r0:
                if r0.ok:
                    rows = ((await r0.json()).get("data") or {}).get("results") or []
                    for row in rows:
                        if row.get("name") == name and row.get("id"):
                            return str(row["id"])
            async with http.post(
                f"{LIVEAVATAR_BASE}/contexts",
                headers=headers,
                json={"name": name, "prompt": prompt, "opening_text": ""},
            ) as r1:
                if r1.ok:
                    return str(((await r1.json()).get("data") or {}).get("id") or "") or None
    except Exception:
        return None
    return None


async def ensure_default_zh_context(api_key: str) -> str | None:
    return await ensure_named_context(
        api_key,
        "eval_zh_probe_ctx",
        "你是一位友好简洁的中文对话助手。请用自然简洁的中文直接回答用户问题，每次回复1到2句话。",
    )


async def ensure_default_listen_context(api_key: str) -> str | None:
    return await ensure_named_context(
        api_key,
        "eval_zh_listen_ctx",
        "你现在是一个安静、专注的倾听者。用户正在连续讲话，请保持自然注视、轻微点头和眨眼，绝对不要出声或打断用户说话。",
    )


async def ensure_default_listen_context_en(api_key: str) -> str | None:
    return await ensure_named_context(
        api_key,
        "eval_en_listen_ctx",
        "You are a silent, attentive English listener. Keep natural eye contact, subtle nods, and blinks; NEVER speak or interrupt the user.",
    )


async def run_full_mode_session(
    api_key: str,
    avatar_id: str,
    context_id: str | None,
    voice_id: str | None,
    language: str,
    ref_png: Path,
    body_coro: Any,
    is_sandbox: bool = False,
    warmup_s: float = 1.2,
) -> float:
    """Connect HeyGen LiveAvatar FULL mode over LiveKit RTC with SOURCE_MICROPHONE + 45s keep_alive + transcript capture."""
    from livekit import rtc

    if not context_id:
        context_id = await ensure_default_zh_context(api_key)
    session_token, start_data = await create_and_start_session(
        api_key, "FULL", avatar_id, is_sandbox=is_sandbox, context_id=context_id, voice_id=voice_id, language=language
    )
    session_id = start_data["session_id"]
    lk_url = start_data["livekit_url"]
    lk_token = start_data["livekit_client_token"]

    room = rtc.Room()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=LITE_SR)
    transcripts: list[str] = []
    transcript_evt = asyncio.Event()
    speak_done_evt = asyncio.Event()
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
        async for ev in rtc.AudioStream(track, sample_rate=LITE_SR, num_channels=1):
            if stop_evt.is_set():
                break
            recorder.push_audio_chunk(bytes(ev.frame.data), sr=ev.frame.sample_rate, ts_ms=now_ms())

    @room.on("track_subscribed")
    def _on_sub(track: rtc.Track, pub: Any, participant: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            track_tasks.append(asyncio.create_task(_drain_video(track)))
        elif track.kind == rtc.TrackKind.KIND_AUDIO:
            track_tasks.append(asyncio.create_task(_drain_audio(track)))

    @room.on("data_received")
    def _on_data(dp: Any) -> None:
        try:
            msg = json.loads(bytes(dp.data).decode("utf-8"))
            et = msg.get("event_type")
            if et in ("avatar.transcription", "agent.transcription") and msg.get("text"):
                transcripts.append(str(msg["text"]))
                transcript_evt.set()
            elif et in ("avatar.speak_ended", "agent.speak_ended"):
                speak_done_evt.set()
        except Exception:
            pass

    async def _lk_keepalive() -> None:
        while not stop_evt.is_set():
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=KEEPALIVE_INTERVAL_S)
                break
            except asyncio.TimeoutError:
                payload = json.dumps({"event_type": "session.keep_alive"}).encode("utf-8")
                await room.local_participant.publish_data(payload, topic="agent-control")

    t0 = time.monotonic()
    await room.connect(lk_url, lk_token)
    mic_source = rtc.AudioSource(16000, 1)
    mic_track = rtc.LocalAudioTrack.create_audio_track("microphone", mic_source)
    # CRITICAL (empirically verified 2026-12-23): SOURCE_MICROPHONE is REQUIRED or LiveAvatar ignores user audio!
    await room.local_participant.publish_track(
        mic_track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    ka_task = asyncio.create_task(_lk_keepalive())

    async def _stream_mic(wav_p: Path) -> tuple[float, float, float]:
        pcm16, dur_s = resample_wav_to_pcm16(wav_p, 16000)
        frame_samples = 320
        t_s = now_ms()
        for i, ch in enumerate(slice_pcm_chunks(pcm16, 16000, 20)):
            if len(ch) < frame_samples * 2:
                ch = ch + b"\x00" * (frame_samples * 2 - len(ch))
            await mic_source.capture_frame(rtc.AudioFrame(data=ch, sample_rate=16000, num_channels=1, samples_per_channel=frame_samples))
            target = t_s + (i + 1) * 20.0
            slp = (target - now_ms()) / 1000.0
            if slp > 0:
                await asyncio.sleep(slp)
        return t_s, now_ms(), dur_s

    try:
        await asyncio.wait_for(video_ready.wait(), timeout=25.0)
        await asyncio.sleep(warmup_s)
        if not ref_png.is_file():
            recorder.save_ref_persona_png(ref_png)
        await body_coro(recorder, _stream_mic, transcripts, transcript_evt, speak_done_evt)
    finally:
        stop_evt.set()
        ka_task.cancel()
        for t in track_tasks:
            t.cancel()
        await asyncio.gather(ka_task, *track_tasks, return_exceptions=True)
        await room.disconnect()
        await stop_session(session_token, session_id)
        recorder.close()
    return time.monotonic() - t0


async def run_keepalive_130s_gate(api_key: str, avatar_id: str, out_dir: Path) -> None:
    """Post-Essential 2-credit gate proving session.keep_alive every 45s survives past 120s idle cap!"""
    session_token, start_data = await create_and_start_session(api_key, "LITE", avatar_id, is_sandbox=False)
    session_id = start_data["session_id"]
    ws_url = start_data["ws_url"]
    stop_evt = asyncio.Event()
    t0 = time.monotonic()
    alive_130s = False
    try:
        async with websockets.connect(ws_url) as ws:
            ka_task = asyncio.create_task(_keepalive_loop(ws, stop_evt))
            while time.monotonic() - t0 < 130.0:
                await asyncio.sleep(5.0)
                if ws.state.name != "OPEN":
                    raise RuntimeError(f"HeyGen WS closed early at {time.monotonic() - t0:.1f}s (< 130s)!")
            alive_130s = True
            stop_evt.set()
            ka_task.cancel()
            await asyncio.gather(ka_task, return_exceptions=True)
    finally:
        await stop_session(session_token, session_id)

    rep = {"keepalive_interval_s": KEEPALIVE_INTERVAL_S, "elapsed_s": round(time.monotonic() - t0, 2), "survived_130s": alive_130s}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "keepalive_130s_gate.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[KEEPALIVE GATE PASS] {json.dumps(rep)}")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    f2f_ids = ["F2F001"] if args.mode in ("sandbox", "smoke") else load_f2f_ids(args.kit_dir, args.tier)
    f2f_sessions = chunk_cases_by_duration([(c, 20.1) for c in f2f_ids], max_session_s=48.0 if args.mode == "sandbox-free-all" else 1110.0)
    se_spk, se_lst = load_streameval_cases(args.kit_dir, args.tier) if args.tier in ("compact", "full") else ([], [])
    eff_avatar_mode = "fixed" if (args.mode in ("sandbox", "sandbox-free-all") or args.free_115s or not os.environ.get("LIVEAVATAR_AVATAR_ID")) else args.avatar_mode
    return {
        "platform": "heygen",
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "free_115s": bool(getattr(args, "free_115s", False)),
        "avatar_mode_locked": eff_avatar_mode,
        "resolution_locked": "720p (Custom Photo Avatar / Free Fixed 720p)" if eff_avatar_mode == "custom" else "720p/1080p (Fixed Stock Avatar — Wayne locked across Sandbox & LIVE)",
        "f2f_cases": len(f2f_ids),
        "f2f_sessions": len(f2f_sessions),
        "e2e_turns": 1 if args.mode in ("sandbox", "smoke") else len(load_e2e_prompts(args.kit_dir, "zh", args.tier)),
        "listening_cases": 0 if args.mode in ("sandbox", "smoke", "sandbox-free-all") else (1 if args.tier == "compact" else 5),
        "streameval_cases": f"{len(se_spk)} speaking + {len(se_lst)} listening" if se_spk else "skipped in core",
        "keepalive_interval_s": KEEPALIVE_INTERVAL_S,
        "est_credits": (
            "0 credits (is_sandbox=true)"
            if args.mode in ("sandbox", "sandbox-free-all")
            else (
                "2 credits (Free)"
                if args.mode in ("smoke", "keepalive-gate")
                else ("~10.5 credits (2 Free accounts w/ --free-115s, or Essential $99 for full 126s/180s)" if args.tier == "compact" else "109–145 credits (Essential 1,100 cr)")
            )
        ),
    }


async def async_main(args: argparse.Namespace) -> None:
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return

    net = check_clean_network(LIVEAVATAR_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {LIVEAVATAR_HOST} directly!")

    api_key = os.environ.get("LIVEAVATAR_API_KEY")
    if not api_key:
        raise RuntimeError("Missing required env var: LIVEAVATAR_API_KEY (public avatar & contexts are auto-configured if unset!).")

    # Enforce consistent avatar identity across Step 1 (Sandbox) & Step 2 (LIVE)!
    rm_path = args.out_dir / "run_manifest.json"
    existing_rm = json.loads(rm_path.read_text(encoding="utf-8")) if rm_path.is_file() else {}
    env_avatar_id = os.environ.get("LIVEAVATAR_AVATAR_ID")
    if args.avatar_mode == "custom" and args.mode == "prod" and not args.free_115s and not env_avatar_id:
        raise RuntimeError(
            "Requested --avatar-mode custom in prod mode without LIVEAVATAR_AVATAR_ID! "
            "Upload portrait_main.png in LiveAvatar Studio and export LIVEAVATAR_AVATAR_ID, or pass --avatar-mode fixed."
        )
    if env_avatar_id:
        avatar_id = env_avatar_id
    elif existing_rm.get("avatar_id_locked"):
        avatar_id = str(existing_rm["avatar_id_locked"])
    elif args.mode in ("sandbox", "sandbox-free-all"):
        avatar_id = SANDBOX_WAYNE_AVATAR_ID
    else:
        avatar_id = await ensure_default_public_avatar(api_key, prefer_wayne=True)

    if existing_rm.get("avatar_id_locked") and str(existing_rm["avatar_id_locked"]) != avatar_id:
        raise RuntimeError(
            f"[IDENTITY GUARD] {rm_path} already locked avatar_id={existing_rm['avatar_id_locked']}, "
            f"refusing to mix different avatar_id={avatar_id} in the same submission directory! "
            "Use the same LIVEAVATAR_AVATAR_ID or output to a fresh --out-dir."
        )

    if args.mode == "keepalive-gate":
        await run_keepalive_130s_gate(api_key, avatar_id, args.out_dir)
        return

    eff_avatar_mode = "fixed" if (args.mode in ("sandbox", "sandbox-free-all") or args.free_115s or not env_avatar_id) else args.avatar_mode
    is_free_window = bool(args.free_115s)
    plan_cost = (
        "$0 Free (--free-115s)"
        if is_free_window
        else ("$99/mo Essential (1,100 cr)" if args.mode == "prod" else "$0 Sandbox/Smoke")
    )
    manifest_updates: dict[str, Any] = {"avatar_id_locked": avatar_id}
    if args.mode == "prod":
        manifest_updates["pricing_usd_per_min"] = plan_cost
        manifest_updates["avatar_mode"] = eff_avatar_mode
        manifest_updates["heygen_free_window"] = is_free_window
    init_submission_skeleton(
        args.out_dir, "heygen", eff_avatar_mode, plan_cost, "cloud_api", args.tier,
        extra_fields={"avatar_id_locked": avatar_id, "heygen_free_window": is_free_window},
        update_existing=manifest_updates,
    )
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)
    ref_png = args.out_dir / "ref_persona.png"
    is_sb = args.mode in ("sandbox", "sandbox-free-all")
    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    # Key T4/T6 ledger by window variant so upgrading from --free-115s to Essential (126s/180s) NEVER skips!
    win_suffix = ":free115" if is_free_window else ":fullwin"

    f2f_ids = ["F2F001"] if args.mode in ("sandbox", "smoke") else load_f2f_ids(args.kit_dir, args.tier)
    if args.f2f_range and "-" in args.f2f_range:
        lo, hi = [int(x) for x in args.f2f_range.split("-", 1)]
        f2f_ids = f2f_ids[max(0, lo - 1):hi]
    if "t1" in sel_tasks:
        # In 0-credit Sandbox mode, pack <= 48s/session so every session stays strictly under 60s cap!
        if is_sb and args.mode == "sandbox-free-all":
            mf = json.loads((args.kit_dir / "manifests/f2f_100_case_manifest.json").read_text(encoding="utf-8"))
            dur_map = {c["case_id"]: float(c.get("duration_s", 22.0)) for c in (mf.get("cases") or mf) if isinstance(c, dict) and "case_id" in c}
            f2f_batches = chunk_cases_by_duration([(c, dur_map.get(c, 22.0)) for c in f2f_ids], max_session_s=48.0, gap_s=1.5)
        else:
            f2f_batches = chunk_cases_by_duration([(c, 20.1) for c in f2f_ids], max_session_s=1110.0)
        for s_idx, batch_ids in enumerate(f2f_batches):
            print(f"[T1] LITE Session {s_idx + 1}/{len(f2f_batches)}: {len(batch_ids)} clips (sandbox={is_sb})", flush=True)
            batch = [
                (cid, args.kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav", args.out_dir / f"f2f_100/{cid}.mp4", args.out_dir / f"f2f_100/telemetry/{cid}.json")
                for cid in batch_ids
            ]
            await run_lite_ws_batch(api_key, avatar_id, is_sb, batch, "f2f_passthrough", ref_png, net["wan_rtt_ms"], budget, ledger)
            if is_sb:
                await asyncio.sleep(1.5)

    if args.mode in ("sandbox", "smoke"):
        print(f"[{args.mode.upper()} PASS] HeyGen LITE verified! Total est billed: {ledger.total_billed_min()} min.")
        return

    # T2: E2E Conversation (FULL mode — 0 cr in sandbox-free-all [1 prompt/session < 60s], 2 cr/m in prod)
    ctx_e2e = os.environ.get("LIVEAVATAR_CONTEXT_ID") or await ensure_default_zh_context(api_key)
    ctx_listen_zh = os.environ.get("LIVEAVATAR_LISTEN_CONTEXT_ID") or await ensure_default_listen_context(api_key) or ctx_e2e
    ctx_listen_en = os.environ.get("LIVEAVATAR_LISTEN_CONTEXT_EN_ID") or await ensure_default_listen_context_en(api_key) or ctx_listen_zh
    voice_id = os.environ.get("LIVEAVATAR_VOICE_ID")
    prompts = load_e2e_prompts(args.kit_dir, "zh", args.tier)
    log_path = args.out_dir / "e2e_conv/e2e_conv_log.jsonl"

    if "t2" in sel_tasks and args.mode == "sandbox-free-all":
        for p in prompts:
            cid = p["case_id"]
            out_mp4 = args.out_dir / f"e2e_conv/{cid}.mp4"
            out_tel = args.out_dir / f"e2e_conv/telemetry/{cid}.json"
            if ledger.is_done(f"e2e:{cid}", out_mp4):
                continue
            async def _one_e2e(recorder: MediaStreamRecorder, stream_mic: Any, transcripts: list[str], tr_evt: asyncio.Event, sd_evt: asyncio.Event, _p: dict = p, _mp4: Path = out_mp4, _tel: Path = out_tel, _cid: str = cid) -> None:
                await asyncio.sleep(1.0)
                recorder.reset()
                tr_evt.clear()
                sd_evt.clear()
                prev_n = len(transcripts)
                t_tx, t_utter_end, dur_s = await stream_mic(args.kit_dir / _p["audio_relpath"])
                try:
                    await asyncio.wait_for(tr_evt.wait(), timeout=24.0)
                    await asyncio.sleep(0.8)
                except asyncio.TimeoutError:
                    pass
                t_end = now_ms()
                onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_utter_end)
                enc = recorder.finalize_mp4(_mp4, trim_start_ms=t_utter_end, trim_end_ms=t_end)
                reply_txt = " ".join(transcripts[prev_n:]).strip()
                tel = TurnTelemetry(
                    case_id=_cid, task="e2e_conv", system_id="heygen",
                    t_request_sent_ms=t_tx, t_utterance_end_ms=t_utter_end,
                    t_first_audio_ms=onset["t_rx_audio_onset_ms"], t_first_video_ms=onset["t_lip_onset_ms"],
                    chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                )
                _tel.parent.mkdir(parents=True, exist_ok=True)
                _tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                append_e2e_log_dedup(log_path, {
                    "case_id": _cid, "prompt_text": _p["text"], "assistant_text": reply_txt,
                    "interrupted": False, "t_utterance_end_ms": round(t_utter_end, 2),
                    "t_first_audio_ms": onset["t_rx_audio_onset_ms"],
                })
                ledger.mark_done(f"e2e:{_cid}", _mp4, billed_est_s=0.0)
            await run_full_mode_session(api_key, avatar_id, ctx_e2e, voice_id, "zh", ref_png, _one_e2e, is_sandbox=True)
            await asyncio.sleep(1.5)
    elif "t2" in sel_tasks:
      pending_e2e = [p for p in prompts if not ledger.is_done(f"e2e:{p['case_id']}", args.out_dir / f"e2e_conv/{p['case_id']}.mp4")]
      e2e_chunk_sz = 3 if args.free_115s else max(1, len(pending_e2e))
      for b_idx in range(0, len(pending_e2e), e2e_chunk_sz):
        batch_p = pending_e2e[b_idx : b_idx + e2e_chunk_sz]
        async def _e2e_body(recorder: MediaStreamRecorder, stream_mic: Any, transcripts: list[str], tr_evt: asyncio.Event, sd_evt: asyncio.Event, _batch: list = batch_p) -> None:
          for p in _batch:
              cid = p["case_id"]
              out_mp4 = args.out_dir / f"e2e_conv/{cid}.mp4"
              out_tel = args.out_dir / f"e2e_conv/telemetry/{cid}.json"
              recorder.reset()
              tr_evt.clear()
              sd_evt.clear()
              prev_n = len(transcripts)
              t_tx, t_utter_end, dur_s = await stream_mic(args.kit_dir / p["audio_relpath"])
              try:
                  await asyncio.wait_for(tr_evt.wait(), timeout=24.0)
                  await asyncio.sleep(0.8)
              except asyncio.TimeoutError:
                  pass
              t_end = now_ms()
              onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_utter_end)
              enc = recorder.finalize_mp4(out_mp4, trim_start_ms=t_utter_end, trim_end_ms=t_end)
              reply_txt = " ".join(transcripts[prev_n:]).strip()
              tel = TurnTelemetry(
                  case_id=cid, task="e2e_conv", system_id="heygen",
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
              ledger.mark_done(f"e2e:{cid}", out_mp4, billed_est_s=(dur_s + 10.0) * 2.0)

        el_e2e = await run_full_mode_session(api_key, avatar_id, ctx_e2e, voice_id, "zh", ref_png, _e2e_body)
        budget.charge(el_e2e * 2.0)

    if args.mode == "sandbox-free-all":
        if "t3" in sel_tasks and args.tier in ("compact", "full"):
            speaking, _ = load_streameval_cases(args.kit_dir, args.tier)
            spk_ids = [r["case_id"] for r in speaking]
            spk_map = {r["case_id"]: r for r in speaking}
            for s_idx, b_ids in enumerate(chunk_cases_by_duration([(c, 10.0) for c in spk_ids], max_session_s=45.0, gap_s=1.0)):
                print(f"[T3-SPK] Sandbox LITE Session {s_idx + 1}: {len(b_ids)} clips", flush=True)
                spk_batch = [
                    (spk_map[c]["case_id"].replace(".", "_"), args.kit_dir / spk_map[c]["audio_relpaths"][0], args.out_dir / f"streameval_human55/{spk_map[c]['case_id'].replace('.', '_')}.mp4", args.out_dir / f"streameval_human55/telemetry/{spk_map[c]['case_id'].replace('.', '_')}.json")
                    for c in b_ids
                ]
                await run_lite_ws_batch(api_key, avatar_id, True, spk_batch, "streameval", ref_png, net["wan_rtt_ms"], budget, ledger)
                await asyncio.sleep(1.5)
        print(f"[DONE] HeyGen sandbox-free-all finished ($0 / 0.0 credits!).")
        return

    # T4: Listening (compact: p1; full/core: p1..p5; --free-115s slices to 112.5s so connect+warmup+stream < 120s Free cap while covering [10-30s] & [104-110s]!)
    if "t4" in sel_tasks:
     listen_wav = args.kit_dir / "stimuli/audio/listen_user_126s_16k.wav"
     if args.free_115s:
         listen_wav = slice_first_n_seconds_wav(listen_wav, args.out_dir / "listening_5x126s/_listen_112s_16k.wav", 112.5)
     listen_n = 1 if args.tier == "compact" else 5
     for i in range(1, listen_n + 1):
        cid = f"p{i}"
        out_mp4 = args.out_dir / f"listening_5x126s/{cid}.mp4"
        out_tel = args.out_dir / f"listening_5x126s/telemetry/{cid}.json"
        if ledger.is_done(f"listening:{cid}{win_suffix}", out_mp4):
            continue

        async def _listen_body(recorder: MediaStreamRecorder, stream_mic: Any, _tr: list[str], _te: Any, _se: Any) -> None:
            t_s, t_e, _ = await stream_mic(listen_wav)
            await asyncio.sleep(0.35)
            enc = recorder.finalize_mp4(
                out_mp4, trim_start_ms=t_s, trim_end_ms=t_e,
                avatar_rx_wav_out=out_tel.parent / f"{cid}_avatar_rx.wav",
                mux_driving_wav=listen_wav,
            )
            tel = TurnTelemetry(
                case_id=cid, task="listening_126s", system_id="heygen",
                t_request_sent_ms=t_s, t_utterance_end_ms=t_e,
                chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                notes=f"heygen_full_keepalive45s|win={win_suffix}|avatar_rx_dbfs={enc['avatar_rx_dbfs']}",
            )
            out_tel.parent.mkdir(parents=True, exist_ok=True)
            out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
            ledger.mark_done(f"listening:{cid}{win_suffix}", out_mp4, billed_est_s=240.0)

        el_l = await run_full_mode_session(
            api_key, avatar_id, ctx_listen_zh, voice_id, "zh", ref_png, _listen_body,
            warmup_s=0.4 if args.free_115s else 1.2,
        )
        budget.charge(el_l * 2.0)

    # T5: Barge-In (1s / 2s / 5s, FULL mode) with per-trial ledger resume & merge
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
         trial_box: list[TurnTelemetry] = []

         async def _bi_body(recorder: MediaStreamRecorder, stream_mic: Any, _tr: list[str], _te: Any, _se: Any) -> None:
             t_req, t_trig_end, _ = await stream_mic(trig_wav)
             t_asst_onset = None
             deadline = time.monotonic() + 10.0
             while time.monotonic() < deadline:
                 o = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_trig_end)
                 if o["t_rx_audio_onset_ms"] is not None:
                     t_asst_onset = o["t_rx_audio_onset_ms"]
                     break
                 await asyncio.sleep(0.1)
             await asyncio.sleep(delay_s)
             t_int_start, t_int_end, _ = await stream_mic(int_3s)
             await asyncio.sleep(6.0)
             t_clip_end = now_ms()
             enc_bi = recorder.finalize_mp4(out_mp4, trim_start_ms=t_trig_end, trim_end_ms=t_clip_end)
             m_bi = measure_bargein_from_rx(recorder.audio_chunks, t_int_start, t_int_end)
             trial_box.append(TurnTelemetry(
                 case_id=cid, task="barge_in", system_id="heygen",
                 t_request_sent_ms=t_req, t_utterance_end_ms=t_trig_end,
                 t_first_audio_ms=t_asst_onset, chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"],
                 frame_pts_ms=enc_bi["unique_pts_ms"], av_drift_ms=enc_bi["av_drift_ms"],
                 bargein_delay_s=delay_s, t_interrupt_sent_ms=t_int_start,
                 t_interrupt_utterance_end_ms=t_int_end,
                 t_assistant_stop_ms=m_bi["t_assistant_stop_ms"],
                 t_next_reply_first_audio_ms=m_bi["t_next_reply_first_audio_ms"],
                 graceful=m_bi["graceful"], echo_self_trigger_count=m_bi["echo_self_trigger_count"],
                 notes=f"client_perceived_webrtc_stop|valid={m_bi['valid_trial']}",
             ))

         el_bi = await run_full_mode_session(api_key, avatar_id, ctx_e2e, voice_id, "zh", ref_png, _bi_body)
         budget.charge(el_bi * 2.0)
         if trial_box:
             merge_bargein_report(args.out_dir / "barge_in/barge_in_report.json", trial_box)
             ledger.mark_done(f"barge_in:{cid}", out_mp4, billed_est_s=el_bi * 2.0)

    # T6: Long-180s (LITE WS + 45s keep_alive; --free-115s slices to 112.0s inside Free 120s cap!)
    if "t6" in sel_tasks:
     long_wav = args.kit_dir / "stimuli/audio/long_180s_zh_16k.wav"
     if args.free_115s:
         long_wav = slice_first_n_seconds_wav(long_wav, args.out_dir / "long_180s/_long_112s_zh_16k.wav", 112.0)
     await run_lite_ws_batch(
         api_key, avatar_id, False,
         [("long_180s_zh", long_wav, args.out_dir / "long_180s/long_180s_zh.mp4", args.out_dir / "long_180s/telemetry_180s.json")],
         "long_180s", ref_png, net["wan_rtt_ms"], budget, ledger,
         ledger_suffix=win_suffix, fast_warmup=args.free_115s,
     )

    # T3: StreamEval (compact: 6 speaking + 6 listening; skips opening session if already done & chunks <=90s in --free-115s!)
    if args.tier in ("compact", "full") and "t3" in sel_tasks:
        speaking, listening = load_streameval_cases(args.kit_dir, args.tier)
        spk_batch = [
            (r["case_id"].replace(".", "_"), args.kit_dir / r["audio_relpaths"][0], args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4", args.out_dir / f"streameval_human55/telemetry/{r['case_id'].replace('.', '_')}.json")
            for r in speaking
        ]
        await run_lite_ws_batch(api_key, avatar_id, False, spk_batch, "streameval", ref_png, net["wan_rtt_ms"], budget, ledger)

        pending_lst = [
            r for r in listening
            if not ledger.is_done(f"streameval:{r['case_id'].replace('.', '_')}", args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4")
        ]
        if pending_lst:
            lst_map = {r["case_id"]: r for r in pending_lst}
            lst_cap_s = 90.0 if args.free_115s else 900.0
            lst_batches = chunk_cases_by_duration(
                [(r["case_id"], float(r.get("audio_total_s") or 12.0)) for r in pending_lst],
                max_session_s=lst_cap_s, gap_s=1.0, warmup_overhead_s=8.0,
            )
            for b_ids in lst_batches:
                batch_rows = [lst_map[c] for c in b_ids]
                async def _se_listen_body(recorder: MediaStreamRecorder, stream_mic: Any, _tr: list[str], _te: Any, _se: Any, _rows: list = batch_rows) -> None:
                    for r in _rows:
                        cid = r["case_id"].replace(".", "_")
                        out_mp4 = args.out_dir / f"streameval_human55/{cid}.mp4"
                        out_tel = args.out_dir / f"streameval_human55/telemetry/{cid}.json"
                        wav_p = args.kit_dir / r["audio_relpaths"][0]
                        recorder.reset()
                        t_s, t_e, dur_s = await stream_mic(wav_p)
                        await asyncio.sleep(0.3)
                        enc = recorder.finalize_mp4(
                            out_mp4, trim_start_ms=t_s, trim_end_ms=t_e,
                            avatar_rx_wav_out=out_tel.parent / f"{cid}_avatar_rx.wav",
                            mux_driving_wav=wav_p,
                        )
                        tel = TurnTelemetry(
                            case_id=cid, task="streameval", system_id="heygen",
                            t_request_sent_ms=t_s, t_utterance_end_ms=t_e,
                            chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"], frame_pts_ms=enc["unique_pts_ms"], av_drift_ms=enc["av_drift_ms"],
                        )
                        out_tel.parent.mkdir(parents=True, exist_ok=True)
                        out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                        ledger.mark_done(f"streameval:{cid}", out_mp4, billed_est_s=(dur_s + 0.5) * 2.0)

                el_se = await run_full_mode_session(api_key, avatar_id, ctx_listen_en, voice_id, "en", ref_png, _se_listen_body)
                budget.charge(el_se * 2.0)

    print(f"[DONE] HeyGen {args.mode}/{args.tier} finished. Total est credits/min: {ledger.total_billed_min()}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="HeyGen LiveAvatar Headless Zero-Waste Runner")
    ap.add_argument("--mode", choices=["sandbox", "smoke", "keepalive-gate", "prod", "sandbox-free-all"], default="sandbox")
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="full")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t1,t2,t3,t4,t5,t6 or all")
    ap.add_argument("--f2f-range", default="", help="Optional 1-indexed inclusive slice of F2F cases, e.g. 1-50")
    ap.add_argument("--free-115s", action="store_true", help="Slice T4 listening & T6 long to 115s to fit inside HeyGen Free 120s session cap ($0)")
    ap.add_argument("--avatar-mode", choices=["custom", "fixed"], default="custom")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-budget-min", type=float, default=160.0)
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
