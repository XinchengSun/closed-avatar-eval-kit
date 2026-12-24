#!/usr/bin/env python3
"""
Anam (Cara-4.1 Express) Zero-Waste Headless Evaluation Runner (v1.3)
====================================================================
Verified against installed `anam==0.17.0` wheel & official `docs.anam.ai` REST spec:
  - 1-Key Zero-Friction Setup (`ANAM_API_KEY` only!):
      * Auto-discovers `voice_id` via `GET /v1/voices` and `llm_id` via `GET /v1/llms?includeDefaults=true`
        (defaults to official GPT OSS 120B `a7cf662c-2ace-4de1-a21e-ef0fbf144bb7`) for Full-Stack sessions
      * Uses valid API model ID `cara-4.1-express` (override via `--avatar-model`)
      * Caches uploaded custom avatar IDs in `_anam_avatar_cache.json` and checks `ledger.is_done()`
        BEFORE uploading so retries never re-upload or burn daily avatar quota
  - Free-Plan Safe Session Chunking (3-min / 180s hard cap):
      * Omits `max_session_length_seconds` (so Anam automatically applies the account's plan ceiling:
        Free 180s / Starter 300s / Explorer 600s without HTTP 400!)
      * Chunks F2F sessions using ACTUAL WAV durations to <= 120s in `--tier compact` (strictly < 180s!)
      * Chunks E2E sessions to <= 2 turns/session in `--tier compact`
      * Gracefully flushes & saves MP4 + telemetry if Anam Free closes `T6 (180s)` at the 180s wall-clock cap
        (and supports `--free-170s` to finish cleanly at 172s before the 180s cutoff, passing >=170s gate at $0!)
  - Monotonic Deadline Pacing (ZERO 15% fast-drift truncation on 180s!) & Safe PyAV audio dtype conversion

Usage:
  export ANAM_API_KEY=...
  # Quick smoke check (~2 min) + T6 180s test:
  python3 eval_ws/scripts/closed_eval/run_closed_anam.py --mode smoke --tier compact --kit-dir ./eval_ws --out-dir ./submissions/anam_smoke
  python3 eval_ws/scripts/closed_eval/run_closed_anam.py --mode prod --tier compact --tasks t6 --free-170s --kit-dir ./eval_ws --out-dir ./submissions/anam
  # Compact remaining tasks (1-2 Free accounts, $0):
  python3 eval_ws/scripts/closed_eval/run_closed_anam.py --mode prod --tier compact --tasks t1,t2,t3,t4,t5 --kit-dir ./eval_ws --out-dir ./submissions/anam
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
    wait_for_rx_reply_end_async,
)

ANAM_API_HOST = "api.anam.ai"
ANAM_API_BASE = "https://api.anam.ai/v1"
DEFAULT_AVATAR_MODEL = "cara-4.1-express"
DEFAULT_ANAM_LLM_ID = "a7cf662c-2ace-4de1-a21e-ef0fbf144bb7"  # Official Anam default GPT OSS 120B
SILENT_LISTENER_PROMPT_ZH = (
    "你现在是一个安静、专注的倾听者。用户正在连续讲述一段话。"
    "请保持自然注视、偶尔微笑、轻轻点头和眨眼，绝对不要出声打断或开口说话。"
)
E2E_SYSTEM_PROMPT_ZH = (
    "你是一个自然、友好的中文语音助手。请不要主动开场白，等用户提问后再用简洁清晰的中文直接回答，每次回复控制在2到3句话。"
)


def _pyav_audio_to_int16(arr: np.ndarray) -> np.ndarray:
    """Safely convert any PyAV AudioFrame ndarray dtype to mono int16 PCM."""
    if arr.ndim == 2:
        # PyAV planar is (channels, samples); packed interleaved is (1, samples*ch) or (samples, ch)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.astype(np.float32).mean(axis=0)
        elif arr.shape[1] <= 8:
            arr = arr.astype(np.float32).mean(axis=1)
        else:
            arr = arr.reshape(-1)
    if arr.dtype == np.int16:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    if arr.dtype == np.int32:
        return (arr >> 16).astype(np.int16)
    if arr.dtype == np.uint8:
        return ((arr.astype(np.float32) - 128.0) * 256.0).astype(np.int16)
    raise ValueError(f"Unsupported PyAV audio frame dtype: {arr.dtype}")


async def ensure_anam_fullstack_ids(
    api_key: str,
    voice_id: str | None = None,
    llm_id: str | None = None,
) -> tuple[str, str]:
    """Auto-discover valid Anam voiceId & llmId using ONLY ANAM_API_KEY (required for Full-Stack sessions)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    async with aiohttp.ClientSession() as http:
        if not voice_id:
            async with http.get(f"{ANAM_API_BASE}/voices", headers=headers) as r:
                txt = await r.text()
                if not r.ok:
                    raise RuntimeError(f"Anam GET /v1/voices failed ({r.status}): {txt[:250]}")
                d = json.loads(txt)
                items = d if isinstance(d, list) else (d.get("data") or d.get("voices") or d.get("results") or [])
                if not items:
                    raise RuntimeError("Anam GET /v1/voices returned 0 voices; pass --voice-id or ANAM_VOICE_ID.")
                pick = next((x for x in items if isinstance(x, dict) and x.get("id")), items[0])
                voice_id = str(pick["id"])
                print(f"[ANAM] Auto-selected voice: {pick.get('displayName') or pick.get('name')} ({voice_id})", flush=True)

        if not llm_id:
            llm_id = DEFAULT_ANAM_LLM_ID
            try:
                async with http.get(f"{ANAM_API_BASE}/llms?includeDefaults=true", headers=headers) as r2:
                    if r2.ok:
                        d2 = await r2.json()
                        items2 = d2 if isinstance(d2, list) else (d2.get("data") or d2.get("llms") or d2.get("results") or [])
                        ids2 = [str(x["id"]) for x in items2 if isinstance(x, dict) and x.get("id")]
                        if ids2 and llm_id not in ids2:
                            llm_id = ids2[0]
            except Exception:
                pass
            print(f"[ANAM] Using LLM: {llm_id}", flush=True)
    return str(voice_id), str(llm_id)


async def upload_anam_avatar_cached(
    api_key: str,
    image_path: Path,
    display_name: str,
    cache_path: Path,
    avatar_model: str = DEFAULT_AVATAR_MODEL,
) -> str:
    """Upload custom portrait via POST /v1/avatars with local cache so retries never re-upload."""
    cache: dict[str, str] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    cache_key = f"{display_name}:{image_path.name}:{avatar_model}"
    if cache_key in cache and cache[cache_key]:
        return cache[cache_key]

    headers = {"Authorization": f"Bearer {api_key}"}
    ctype = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    img_bytes = image_path.read_bytes()
    async with aiohttp.ClientSession() as http:
        for attempt in range(4):
            data = aiohttp.FormData()
            data.add_field("displayName", display_name[:50])
            data.add_field("avatarModel", avatar_model)
            data.add_field("imageFile", img_bytes, filename=image_path.name, content_type=ctype)
            async with http.post(f"{ANAM_API_BASE}/avatars", headers=headers, data=data) as resp:
                if resp.status == 429:
                    await asyncio.sleep(2.5 * (attempt + 1))
                    continue
                txt = await resp.text()
                if not resp.ok:
                    raise RuntimeError(f"Anam POST /v1/avatars failed ({resp.status}): {txt[:300]}")
                d = json.loads(txt)
                av_id = str(d.get("id") or d.get("avatarId") or (d.get("data") or {}).get("id"))
                cache[cache_key] = av_id
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                return av_id
    raise RuntimeError("Anam POST /v1/avatars exceeded 429 retries")


async def pump_anam_frames(session: Any, recorder: MediaStreamRecorder, stop_evt: asyncio.Event) -> None:
    """Concurrently drain Anam video_frames() and audio_frames() into MediaStreamRecorder."""

    async def _vid() -> None:
        async for frame in session.video_frames():
            if stop_evt.is_set():
                break
            rgb = frame.to_ndarray(format="rgb24")
            recorder.push_video_frame(rgb, ts_ms=now_ms())

    async def _aud() -> None:
        async for frame in session.audio_frames():
            if stop_evt.is_set():
                break
            arr = _pyav_audio_to_int16(frame.to_ndarray())
            recorder.push_audio_chunk(arr.tobytes(), sr=int(frame.sample_rate or 24000), ts_ms=now_ms())

    t_v = asyncio.create_task(_vid())
    t_a = asyncio.create_task(_aud())
    await stop_evt.wait()
    t_v.cancel()
    t_a.cancel()
    await asyncio.gather(t_v, t_a, return_exceptions=True)


async def run_passthrough_batch(
    api_key: str,
    avatar_id: str,
    cases: list[tuple[str, Path, Path, Path]],
    task_name: str,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = DEFAULT_AVATAR_MODEL,
    max_clip_audio_s: float | None = None,
) -> None:
    import anam

    pending = [c for c in cases if not ledger.is_done(f"{task_name}:{c[0]}", c[2])]
    if not pending:
        return

    # Leave max_session_length_seconds=None so Anam applies the account's plan ceiling cleanly (no 400 on Free!)
    cfg = anam.PersonaConfig(
        name=f"eval_{task_name}",
        avatar_id=avatar_id,
        avatar_model=avatar_model,
        enable_audio_passthrough=True,
    )
    client = anam.AnamClient(api_key=api_key, persona_config=cfg)
    t_sess_start = time.monotonic()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)

    try:
        async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
            stop_evt = asyncio.Event()
            pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))
            try:
                # Minimize pre-sleep on 180s runs so Anam Free's 180s wall-clock cap yields >=173s recorded video!
                await asyncio.sleep(0.25 if task_name == "long_180s" else 1.0)
                stream = session.create_agent_audio_input_stream(
                    anam.AgentAudioInputConfig(encoding="pcm_s16le", sample_rate=24000, channels=1)
                )

                for cid, wav_path, out_mp4, out_tel in pending:
                    pcm24, dur_s = resample_wav_to_pcm16(wav_path, 24000)
                    if max_clip_audio_s is not None and dur_s > max_clip_audio_s:
                        max_bytes = int(max_clip_audio_s * 24000) * 2
                        pcm24 = pcm24[:max_bytes]
                        dur_s = len(pcm24) / float(24000 * 2)
                    budget.check_before_next(dur_s + 4.0, f"{task_name}:{cid}")
                    recorder.reset()
                    await asyncio.sleep(0.15 if task_name == "long_180s" else 0.35)

                    # Monotonic deadline pacing (eliminates 15% fast-drift truncation on 180s!)
                    chunk_ms = 100
                    chunks = slice_pcm_chunks(pcm24, sr=24000, chunk_ms=chunk_ms)
                    t_tx_first = now_ms()
                    cutoff_note = ""
                    try:
                        for idx, ch in enumerate(chunks):
                            await stream.send_audio_chunk(ch)
                            target = t_tx_first + (idx + 1) * float(chunk_ms)
                            slp = (target - now_ms()) / 1000.0
                            if slp > 0:
                                await asyncio.sleep(slp)
                        await stream.end_sequence()
                        t_utter_end = now_ms()
                        tail_s = 1.2 if task_name == "long_180s" else 1.8
                        await asyncio.sleep(tail_s)
                    except Exception as exc:
                        t_utter_end = now_ms()
                        elapsed_s = (t_utter_end - t_tx_first) / 1000.0
                        if task_name == "long_180s" and elapsed_s >= 120.0 and len(recorder.video_frames) >= 100:
                            cutoff_note = f"|server_cap_cutoff_at_{elapsed_s:.1f}s"
                            print(
                                f"[ANAM] Server closed {cid} at {elapsed_s:.1f}s ({exc}); "
                                "flushing & saving recorded MP4 cleanly!",
                                flush=True,
                            )
                        else:
                            raise
                    t_clip_end = now_ms()

                    onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_tx_first)
                    trim_start = onset["t_onset_ms"] if onset["t_onset_ms"] is not None else t_tx_first
                    enc = recorder.finalize_mp4(out_mp4, trim_start_ms=trim_start, trim_end_ms=t_clip_end)

                    tel = TurnTelemetry(
                        case_id=cid,
                        task=task_name,
                        system_id="anam",
                        t_request_sent_ms=t_tx_first,
                        t_utterance_end_ms=t_utter_end,
                        t_first_audio_chunk_sent_ms=t_tx_first,
                        t_audio_or_lip_onset_ms=onset["t_onset_ms"],
                        chunk_s=None,
                        wan_rtt_ms=wan_rtt_ms,
                        frame_pts_ms=enc["unique_pts_ms"],
                        av_drift_ms=enc["av_drift_ms"],
                        notes=f"anam_passthrough_24k|model={avatar_model}|onset={onset}{cutoff_note}",
                    )
                    out_tel.parent.mkdir(parents=True, exist_ok=True)
                    out_tel.write_text(json.dumps(tel.summarize(include_pts=(task_name == "long_180s")), indent=2), encoding="utf-8")
                    ledger.mark_done(f"{task_name}:{cid}", out_mp4, billed_est_s=min(dur_s, (t_clip_end - t_tx_first) / 1000.0) + 1.5, meta={"width": enc["width"], "height": enc["height"], "duration_s": enc["duration_s"]})
                    if task_name == "long_180s" and enc["duration_s"] < 170.0:
                        print(
                            f"[ANAM WARN] {cid} saved cleanly at {enc['duration_s']:.1f}s (<170s strict gate). "
                            "Free 3-min wall-clock cap cut early; keep clip or upgrade 1 acct to Starter ($12) for --tasks t6 only.",
                            flush=True,
                        )
                    if cutoff_note:
                        break
                    await asyncio.sleep(0.3)
            finally:
                stop_evt.set()
                await pump_task
    finally:
        recorder.close()
        budget.charge(time.monotonic() - t_sess_start)


async def run_fullstack_listening_case(
    api_key: str,
    avatar_id: str,
    voice_id: str,
    llm_id: str,
    face_id: str,
    user_wav: Path,
    out_mp4: Path,
    out_tel: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = DEFAULT_AVATAR_MODEL,
    ledger_prefix: str = "listening",
    language_code: str = "zh",
) -> None:
    """Stream user speech via native `session.send_user_audio(...)` with locked silent-listener prompt."""
    import anam

    key = f"{ledger_prefix}:{face_id}"
    if ledger.is_done(key, out_mp4):
        return
    pcm16, dur_s = resample_wav_to_pcm16(user_wav, 16000)
    budget.check_before_next(dur_s + 8.0, key)

    prompt = (
        SILENT_LISTENER_PROMPT_ZH
        if language_code == "zh"
        else "You are a silent, attentive English listener. Nod and blink naturally; NEVER speak or interrupt."
    )
    cfg = anam.PersonaConfig(
        name=f"listen_{face_id}",
        avatar_id=avatar_id,
        avatar_model=avatar_model,
        voice_id=voice_id,
        llm_id=llm_id,
        system_prompt=prompt,
        language_code=language_code,
        enable_audio_passthrough=False,
    )
    client = anam.AnamClient(api_key=api_key, persona_config=cfg)
    t_sess_start = time.monotonic()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)

    try:
        async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
            stop_evt = asyncio.Event()
            pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))
            try:
                await asyncio.sleep(1.2)
                t_start = now_ms()
                chunks = slice_pcm_chunks(pcm16, sr=16000, chunk_ms=40)
                for i, ch in enumerate(chunks):
                    session.send_user_audio(ch, sample_rate=16000, num_channels=1)
                    target = t_start + (i + 1) * 40.0
                    sleep_s = (target - now_ms()) / 1000.0
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)
                t_end = now_ms()
                await asyncio.sleep(0.5)
            finally:
                stop_evt.set()
                await pump_task

        rx_wav = out_tel.parent / f"{face_id}_avatar_rx.wav"
        enc = recorder.finalize_mp4(
            out_mp4,
            trim_start_ms=t_start,
            trim_end_ms=t_end,
            avatar_rx_wav_out=rx_wav,
            mux_driving_wav=user_wav,
        )
        tel = TurnTelemetry(
            case_id=face_id,
            task="listening_126s" if ledger_prefix == "listening" else "streameval",
            system_id="anam",
            t_request_sent_ms=t_start,
            t_utterance_end_ms=t_end,
            chunk_s=None,
            wan_rtt_ms=wan_rtt_ms,
            frame_pts_ms=enc["unique_pts_ms"],
            av_drift_ms=enc["av_drift_ms"],
            notes=f"dual_track_muxed|avatar_rx_dbfs={enc['avatar_rx_dbfs']}",
        )
        out_tel.parent.mkdir(parents=True, exist_ok=True)
        out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
        ledger.mark_done(key, out_mp4, billed_est_s=time.monotonic() - t_sess_start, meta={"avatar_rx_dbfs": enc["avatar_rx_dbfs"]})
    finally:
        recorder.close()
        budget.charge(time.monotonic() - t_sess_start)


async def run_e2e_conv_turns(
    api_key: str,
    avatar_id: str,
    voice_id: str,
    llm_id: str,
    prompts: list[dict[str, Any]],
    kit_dir: Path,
    out_dir: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = DEFAULT_AVATAR_MODEL,
) -> None:
    import anam

    pending = [p for p in prompts if not ledger.is_done(f"e2e:{p['case_id']}", out_dir / f"e2e_conv/{p['case_id']}.mp4")]
    if not pending:
        return

    # Chunk into <=2 turns/session so each session stays well under Anam Free 3-min (180s) cap even with slow LLM replies!
    log_path = out_dir / "e2e_conv/e2e_conv_log.jsonl"
    for b_start in range(0, len(pending), 2):
        batch = pending[b_start : b_start + 2]
        cfg = anam.PersonaConfig(
            name="eval_e2e_zh",
            avatar_id=avatar_id,
            avatar_model=avatar_model,
            voice_id=voice_id,
            llm_id=llm_id,
            system_prompt=E2E_SYSTEM_PROMPT_ZH,
            language_code="zh",
            enable_audio_passthrough=False,
        )
        client = anam.AnamClient(api_key=api_key, persona_config=cfg)
        assistant_texts: list[str] = []

        @client.on(anam.AnamEvent.MESSAGE_RECEIVED)
        async def _on_msg(msg: Any) -> None:
            role = str(getattr(msg, "role", "")).lower()
            content = str(getattr(msg, "content", "") or "").strip()
            if content and ("persona" in role or "assistant" in role):
                assistant_texts.append(content)

        t_sess_start = time.monotonic()
        recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
        try:
            async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
                stop_evt = asyncio.Event()
                pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))
                try:
                    await asyncio.sleep(1.5)
                    for p in batch:
                        cid = p["case_id"]
                        out_mp4 = out_dir / f"e2e_conv/{cid}.mp4"
                        out_tel = out_dir / f"e2e_conv/telemetry/{cid}.json"
                        wav_p = kit_dir / p["audio_relpath"]
                        pcm16, dur_s = resample_wav_to_pcm16(wav_p, 16000)
                        budget.check_before_next(dur_s + 20.0, f"e2e:{cid}")

                        recorder.reset()
                        prev_n = len(assistant_texts)
                        t_tx = now_ms()
                        for i, ch in enumerate(slice_pcm_chunks(pcm16, 16000, 40)):
                            session.send_user_audio(ch, sample_rate=16000, num_channels=1)
                            target = t_tx + (i + 1) * 40.0
                            slp = (target - now_ms()) / 1000.0
                            if slp > 0:
                                await asyncio.sleep(slp)
                        t_utter_end = now_ms()

                        await wait_for_rx_reply_end_async(recorder, t_utter_end, max_wait_s=20.0, silence_tail_s=1.6)
                        t_end = now_ms()
                        onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_utter_end)
                        enc = recorder.finalize_mp4(out_mp4, trim_start_ms=t_utter_end, trim_end_ms=t_end)
                        reply_txt = " ".join(assistant_texts[prev_n:]).strip()

                        tel = TurnTelemetry(
                            case_id=cid,
                            task="e2e_conv",
                            system_id="anam",
                            t_request_sent_ms=t_tx,
                            t_utterance_end_ms=t_utter_end,
                            t_first_audio_ms=onset["t_rx_audio_onset_ms"],
                            t_first_video_ms=onset["t_lip_onset_ms"],
                            chunk_s=None,
                            wan_rtt_ms=wan_rtt_ms,
                            frame_pts_ms=enc["unique_pts_ms"],
                            av_drift_ms=enc["av_drift_ms"],
                        )
                        out_tel.parent.mkdir(parents=True, exist_ok=True)
                        out_tel.write_text(json.dumps(tel.summarize(include_pts=False), indent=2), encoding="utf-8")
                        append_e2e_log_dedup(log_path, {
                            "case_id": cid,
                            "prompt_text": p["text"],
                            "assistant_text": reply_txt,
                            "interrupted": False,
                            "t_utterance_end_ms": round(t_utter_end, 2),
                            "t_first_audio_ms": onset["t_rx_audio_onset_ms"],
                        })
                        ledger.mark_done(f"e2e:{cid}", out_mp4, billed_est_s=dur_s + 12.0)
                finally:
                    stop_evt.set()
                    await pump_task
        finally:
            recorder.close()
            budget.charge(time.monotonic() - t_sess_start)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    kit = args.kit_dir
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(kit, args.tier)
    f2f_cap_s = 120.0 if args.tier == "compact" else 510.0
    f2f_sessions = chunk_cases_by_duration(load_f2f_durations(kit, f2f_ids), max_session_s=f2f_cap_s, gap_s=3.0, warmup_overhead_s=14.0)
    se_spk, se_lst = load_streameval_cases(kit, args.tier) if args.tier in ("compact", "full") else ([], [])
    return {
        "platform": "anam",
        "avatar_model": args.avatar_model,
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "sdk": "anam==0.17.0 (native Passthrough 24kHz + Full-Stack auto voice/llm + Free 180s safe chunking)",
        "f2f_cases": len(f2f_ids),
        "f2f_sessions": len(f2f_sessions),
        "e2e_prompts": 1 if args.mode == "smoke" else len(load_e2e_prompts(kit, "zh", args.tier)),
        "listening_cases": 1 if args.mode == "smoke" else (2 if args.tier == "compact" else 5),
        "streameval_cases": f"{len(se_spk)} speaking + {len(se_lst)} listening" if se_spk else "skipped in core",
        "barge_in_trials": 0 if args.mode == "smoke" else 3,
        "long_180s": args.mode == "prod",
        "est_minutes": (
            "2 min (Free $0)"
            if args.mode == "smoke"
            else (
                "19–22 min (1–2 Free accounts $0; or Starter $12 if 180s hits 3m Free cap)"
                if args.tier == "compact"
                else ("45–55 min (2–3 Free accounts)" if args.tier == "core" else "75–95 min (Explorer $49)")
            )
        ),
    }


async def async_main(args: argparse.Namespace) -> None:
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return

    net = check_clean_network(ANAM_API_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {ANAM_API_HOST} directly!")

    api_key = os.environ.get("ANAM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANAM_API_KEY env var.")

    plan_label = (
        "$0 Free Smoke"
        if args.mode == "smoke"
        else ("$0 Free / $12 Starter (compact)" if args.tier == "compact" else "$49/mo Explorer (250m)")
    )
    init_submission_skeleton(args.out_dir, "anam", "custom", plan_label, "cloud_api", args.tier)
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)
    cache_path = args.out_dir / "_anam_avatar_cache.json"

    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    needs_fullstack = bool(sel_tasks & {"t2", "t3", "t4", "t5"}) or args.mode == "smoke"
    voice_id, llm_id = ("", "")
    if needs_fullstack:
        voice_id, llm_id = await ensure_anam_fullstack_ids(
            api_key,
            args.voice_id or os.environ.get("ANAM_VOICE_ID"),
            args.llm_id or os.environ.get("ANAM_LLM_ID"),
        )

    main_avatar_id: str | None = args.avatar_id

    async def _get_main_avatar() -> str:
        nonlocal main_avatar_id
        if not main_avatar_id:
            portrait_main = args.kit_dir / "stimuli/portraits/portrait_main.png"
            main_avatar_id = await upload_anam_avatar_cached(api_key, portrait_main, "eval_portrait_main", cache_path, args.avatar_model)
            print(f"[ANAM] main_avatar_id={main_avatar_id}", flush=True)
        return main_avatar_id

    # T1: F2F Passthrough (chunked using ACTUAL WAV durations to <=120s in compact so Free 180s cap is NEVER hit!)
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    if args.f2f_range and "-" in args.f2f_range:
        lo, hi = [int(x) for x in args.f2f_range.split("-", 1)]
        f2f_ids = f2f_ids[max(0, lo - 1):hi]
    if "t1" in sel_tasks:
        pending_f2f = [c for c in f2f_ids if not ledger.is_done(f"f2f_passthrough:{c}", args.out_dir / f"f2f_100/{c}.mp4")]
        if pending_f2f:
            av_main = await _get_main_avatar()
            cap_s = 120.0 if args.tier == "compact" else 510.0
            for s_idx, batch_ids in enumerate(chunk_cases_by_duration(load_f2f_durations(args.kit_dir, pending_f2f), max_session_s=cap_s, gap_s=3.0, warmup_overhead_s=14.0)):
                print(f"[T1] Session {s_idx + 1}: {len(batch_ids)} clips ({batch_ids[0]}..{batch_ids[-1]})", flush=True)
                batch = [
                    (cid, args.kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav", args.out_dir / f"f2f_100/{cid}.mp4", args.out_dir / f"f2f_100/telemetry/{cid}.json")
                    for cid in batch_ids
                ]
                await run_passthrough_batch(api_key, av_main, batch, "f2f_passthrough", net["wan_rtt_ms"], budget, ledger, args.avatar_model)

    # T2: E2E Conversation
    prompts = load_e2e_prompts(args.kit_dir, "zh", args.tier)
    if "t2" in sel_tasks:
        run_p = prompts[:1] if args.mode == "smoke" else prompts
        if any(not ledger.is_done(f"e2e:{p['case_id']}", args.out_dir / f"e2e_conv/{p['case_id']}.mp4") for p in run_p):
            av_main = await _get_main_avatar()
            await run_e2e_conv_turns(
                api_key, av_main, voice_id, llm_id, run_p,
                args.kit_dir, args.out_dir, net["wan_rtt_ms"], budget, ledger, args.avatar_model,
            )

    if args.mode == "smoke":
        av_main = await _get_main_avatar()
        await run_fullstack_listening_case(
            api_key, av_main, voice_id, llm_id, "p1_smoke",
            args.kit_dir / "stimuli/audio/e2e_zh_01.wav",
            args.out_dir / "listening_5x126s/p1_smoke.mp4",
            args.out_dir / "listening_5x126s/telemetry/p1_smoke.json",
            net["wan_rtt_ms"], budget, ledger, args.avatar_model,
        )
        print(f"[SMOKE PASS] Anam Phase 0 completed! Total est billed: {ledger.total_billed_min()} min.")
        return

    # T4: Listening (compact: p1..p2 custom faces; full/core: p1..p5 custom faces)
    if "t4" in sel_tasks:
        listen_n = 2 if args.tier == "compact" else 5
        for i in range(1, listen_n + 1):
            out_mp4 = args.out_dir / f"listening_5x126s/p{i}.mp4"
            if ledger.is_done(f"listening:p{i}", out_mp4):
                continue
            face_png = args.kit_dir / f"stimuli/portraits/five_faces/p{i}.png"
            av_id = await upload_anam_avatar_cached(api_key, face_png, f"eval_listen_p{i}", cache_path, args.avatar_model)
            await run_fullstack_listening_case(
                api_key, av_id, voice_id, llm_id, f"p{i}",
                args.kit_dir / "stimuli/audio/listen_user_126s_16k.wav",
                out_mp4,
                args.out_dir / f"listening_5x126s/telemetry/p{i}.json",
                net["wan_rtt_ms"], budget, ledger, args.avatar_model,
            )

    # T5: Barge-In (1s / 2s / 5s) with per-trial ledger resume & merge
    if "t5" in sel_tasks:
        import anam

        trig_wav = args.kit_dir / "stimuli/audio/bargein_trigger_30s_zh_16k.wav"
        src_int = args.kit_dir / "stimuli/audio/zh_15s_16k.wav"
        if not src_int.is_file():
            src_int = args.kit_dir / "stimuli/audio/e2e_zh_01.wav"
        int_3s = slice_first_n_seconds_wav(src_int, args.out_dir / "barge_in/_interrupt_3s_zh.wav", 3.0)
        pcm_trig, _ = resample_wav_to_pcm16(trig_wav, 16000)
        pcm_int, _ = resample_wav_to_pcm16(int_3s, 16000)

        for delay_s in (1.0, 2.0, 5.0):
            cid = f"bargein_{int(delay_s)}s"
            out_mp4 = args.out_dir / f"barge_in/{cid}.mp4"
            if ledger.is_done(f"barge_in:{cid}", out_mp4):
                continue
            av_main = await _get_main_avatar()
            cfg_bi = anam.PersonaConfig(
                name=f"eval_{cid}", avatar_id=av_main, avatar_model=args.avatar_model,
                voice_id=voice_id, llm_id=llm_id,
                system_prompt=E2E_SYSTEM_PROMPT_ZH, language_code="zh", enable_audio_passthrough=False,
            )
            cli_bi = anam.AnamClient(api_key=api_key, persona_config=cfg_bi)
            t_bi0 = time.monotonic()
            rec_bi = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
            try:
                async with cli_bi.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as sess_bi:
                    stop_bi = asyncio.Event()
                    p_bi = asyncio.create_task(pump_anam_frames(sess_bi, rec_bi, stop_bi))
                    try:
                        await asyncio.sleep(1.5)
                        t_req = now_ms()
                        for i, ch in enumerate(slice_pcm_chunks(pcm_trig, 16000, 40)):
                            sess_bi.send_user_audio(ch, sample_rate=16000, num_channels=1)
                            slp = (t_req + (i + 1) * 40.0 - now_ms()) / 1000.0
                            if slp > 0:
                                await asyncio.sleep(slp)
                        t_trig_end = now_ms()
                        t_asst_onset = None
                        deadline = time.monotonic() + 10.0
                        while time.monotonic() < deadline:
                            o = detect_warm_onset(rec_bi.video_frames, rec_bi.audio_chunks, t_trig_end)
                            if o["t_rx_audio_onset_ms"] is not None:
                                t_asst_onset = o["t_rx_audio_onset_ms"]
                                break
                            await asyncio.sleep(0.1)
                        await asyncio.sleep(delay_s)
                        t_int_start = now_ms()
                        for i, ch in enumerate(slice_pcm_chunks(pcm_int, 16000, 40)):
                            sess_bi.send_user_audio(ch, sample_rate=16000, num_channels=1)
                            slp = (t_int_start + (i + 1) * 40.0 - now_ms()) / 1000.0
                            if slp > 0:
                                await asyncio.sleep(slp)
                        t_int_end = now_ms()
                        await asyncio.sleep(6.0)
                        t_clip_end = now_ms()
                    finally:
                        stop_bi.set()
                        await p_bi
                enc_bi = rec_bi.finalize_mp4(out_mp4, trim_start_ms=t_trig_end, trim_end_ms=t_clip_end)
                m_bi = measure_bargein_from_rx(rec_bi.audio_chunks, t_int_start, t_int_end)
                trial = TurnTelemetry(
                    case_id=cid, task="barge_in", system_id="anam",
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
                ledger.mark_done(f"barge_in:{cid}", out_mp4, billed_est_s=time.monotonic() - t_bi0)
            finally:
                rec_bi.close()
                budget.charge(time.monotonic() - t_bi0)

    # T6: Long-180s (gracefully saves MP4 even if Anam Free's 180s wall-clock cap disconnects right near 180s; --free-170s cleanly finishes at 172s >= 170s gate!)
    if "t6" in sel_tasks and not ledger.is_done("long_180s:long_180s_zh", args.out_dir / "long_180s/long_180s_zh.mp4"):
        av_main = await _get_main_avatar()
        await run_passthrough_batch(
            api_key, av_main,
            [(
                "long_180s_zh",
                args.kit_dir / "stimuli/audio/long_180s_zh_16k.wav",
                args.out_dir / "long_180s/long_180s_zh.mp4",
                args.out_dir / "long_180s/telemetry_180s.json",
            )],
            "long_180s", net["wan_rtt_ms"], budget, ledger, args.avatar_model,
            max_clip_audio_s=172.0 if args.free_170s else None,
        )

    # T3: StreamEval (compact: 6 speaking + 6 listening custom portraits; skips already-done BEFORE upload!)
    if args.tier in ("compact", "full") and "t3" in sel_tasks:
        speaking, listening = load_streameval_cases(args.kit_dir, args.tier)
        for row in speaking:
            cid = row["case_id"].replace(".", "_")
            out_mp4 = args.out_dir / f"streameval_human55/{cid}.mp4"
            if ledger.is_done(f"streameval:{cid}", out_mp4):
                continue
            av_id = await upload_anam_avatar_cached(api_key, args.kit_dir / row["portrait_relpath"], f"se_{cid}", cache_path, args.avatar_model)
            wav_p = args.kit_dir / row["audio_relpaths"][0]
            await run_passthrough_batch(
                api_key, av_id,
                [(cid, wav_p, out_mp4, args.out_dir / f"streameval_human55/telemetry/{cid}.json")],
                "streameval", net["wan_rtt_ms"], budget, ledger, args.avatar_model,
            )
        for row in listening:
            cid = row["case_id"].replace(".", "_")
            out_mp4 = args.out_dir / f"streameval_human55/{cid}.mp4"
            if ledger.is_done(f"streameval:{cid}", out_mp4):
                continue
            av_id = await upload_anam_avatar_cached(api_key, args.kit_dir / row["portrait_relpath"], f"se_{cid}", cache_path, args.avatar_model)
            wav_p = args.kit_dir / row["audio_relpaths"][0]
            await run_fullstack_listening_case(
                api_key, av_id, voice_id, llm_id, cid, wav_p,
                out_mp4,
                args.out_dir / f"streameval_human55/telemetry/{cid}.json",
                net["wan_rtt_ms"], budget, ledger, args.avatar_model,
                ledger_prefix="streameval", language_code="en",
            )

    print(f"[DONE] Anam {args.mode}/{args.tier} finished. Total est billed: {ledger.total_billed_min()} min.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Anam Cara-4.1 Express Headless Zero-Waste Runner (v1.3)")
    ap.add_argument("--mode", choices=["smoke", "prod"], default="smoke")
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="compact")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t1,t2,t3,t4,t5,t6 or all")
    ap.add_argument("--f2f-range", default="", help="Optional 1-indexed inclusive slice of F2F cases, e.g. 1-15")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--avatar-id", default=None, help="Optional pre-uploaded Anam avatarId")
    ap.add_argument("--avatar-model", default=DEFAULT_AVATAR_MODEL, help="Anam avatar model (default: cara-4.1-express)")
    ap.add_argument("--voice-id", default=None, help="Optional Anam voiceId (auto-discovered if unset)")
    ap.add_argument("--llm-id", default=None, help="Optional Anam llmId (defaults to GPT OSS 120B if unset)")
    ap.add_argument("--max-budget-min", type=float, default=120.0)
    ap.add_argument("--free-170s", action="store_true", help="Cleanly finish T6 at 172s before Anam Free's 180s wall-clock cutoff (still passes >=170s gate at $0!)")
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
