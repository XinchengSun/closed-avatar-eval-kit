#!/usr/bin/env python3
"""
Anam (Cara-4.1 Express) Zero-Waste Headless Evaluation Runner (v1.0)
====================================================================
Verified against installed `anam==0.17.0` wheel:
  - Passthrough (T1 f2f_100, T3 speaking, T6 long_180s):
      PersonaConfig(enable_audio_passthrough=True, max_session_length_seconds=580)
      session.create_agent_audio_input_stream(AgentAudioInputConfig("pcm_s16le", 24000, 1))
      await stream.send_audio_chunk(chunk) + MANDATORY await stream.end_sequence()
  - Full-Stack (T2 e2e_conv, T3 listening, T4 listening_5x126s, T5 barge_in):
      Native `session.send_user_audio(audio_bytes, sample_rate=16000, num_channels=1)` (ZERO Playwright!)
      AnamEvent.MESSAGE_RECEIVED / MESSAGE_HISTORY_UPDATED captures LLM transcript for WER
  - Session cap guard: splits F2F-100 into <= 5 sessions (< 510s each, safely under 10-min Explorer cap!)

Usage:
  export ANAM_API_KEY=...
  # Phase 0 ($0 Free Smoke Gate — ~2 min):
  python3 scripts/closed_eval/run_closed_anam.py --mode smoke --kit-dir . --out-dir ./submissions/anam_smoke
  # Phase 1 (Paid Explorer $49 — 86-105 min out of 250 min):
  python3 scripts/closed_eval/run_closed_anam.py --mode prod --tier full --kit-dir . --out-dir ./submissions/anam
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
    chunk_cases_by_duration,
    detect_warm_onset,
    init_submission_skeleton,
    load_e2e_prompts,
    load_f2f_ids,
    load_streameval_cases,
    measure_bargein_from_rx,
    now_ms,
    resample_wav_to_pcm16,
    slice_first_n_seconds_wav,
    slice_pcm_chunks,
    write_bargein_report,
)

ANAM_API_HOST = "api.anam.ai"
ANAM_API_BASE = "https://api.anam.ai/v1"
SILENT_LISTENER_PROMPT_ZH = (
    "你现在是一个安静、专注的倾听者。用户正在连续讲述一段话。"
    "请保持自然注视、偶尔微笑、轻轻点头和眨眼，绝对不要出声打断或开口说话。"
)
E2E_SYSTEM_PROMPT_ZH = (
    "你是一个自然、友好的中文语音助手。请用简洁清晰的中文直接回答用户的问题，每次回复控制在2到4句话。"
)


async def upload_anam_avatar(api_key: str, image_path: Path, display_name: str) -> str:
    """Upload single custom portrait image via POST /v1/avatars (supports unlimited single-photo Custom)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    data = aiohttp.FormData()
    data.add_field("displayName", display_name)
    ctype = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    data.add_field("imageFile", image_path.read_bytes(), filename=image_path.name, content_type=ctype)
    async with aiohttp.ClientSession() as http:
        for attempt in range(4):
            async with http.post(f"{ANAM_API_BASE}/avatars", headers=headers, data=data) as resp:
                if resp.status == 429:
                    await asyncio.sleep(2.5 * (attempt + 1))
                    continue
                txt = await resp.text()
                if not resp.ok:
                    raise RuntimeError(f"Anam POST /v1/avatars failed ({resp.status}): {txt[:300]}")
                d = json.loads(txt)
                return str(d.get("id") or d.get("avatarId") or d["data"]["id"])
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
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            if arr.dtype != np.int16:
                arr = np.clip(arr, -1.0, 1.0)
                arr = (arr * 32767.0).astype(np.int16)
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
    cases: list[tuple[str, Path, Path, Path]],  # (case_id, wav_path, out_mp4, out_tel_json)
    task_name: str,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = "cara-4.1",
) -> None:
    import anam

    pending = [c for c in cases if not ledger.is_done(f"{task_name}:{c[0]}", c[2])]
    if not pending:
        return

    cfg = anam.PersonaConfig(
        name=f"eval_{task_name}",
        avatar_id=avatar_id,
        avatar_model=avatar_model,
        enable_audio_passthrough=True,
        max_session_length_seconds=580,
    )
    client = anam.AnamClient(api_key=api_key, persona_config=cfg)
    t_sess_start = time.monotonic()

    async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
        recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
        stop_evt = asyncio.Event()
        pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))

        # 1.5s warm-up idle baseline (also captures warm idle frames for lip-onset 3-sigma baseline)
        await asyncio.sleep(1.5)
        stream = session.create_agent_audio_input_stream(
            anam.AgentAudioInputConfig(encoding="pcm_s16le", sample_rate=24000, channels=1)
        )

        for cid, wav_path, out_mp4, out_tel in pending:
            pcm24, dur_s = resample_wav_to_pcm16(wav_path, 24000)
            budget.check_before_next(dur_s + 4.0, f"{task_name}:{cid}")
            recorder.reset()
            # Collect 0.4s idle pre-roll for lip baseline calibration
            await asyncio.sleep(0.4)

            chunks = slice_pcm_chunks(pcm24, sr=24000, chunk_ms=100)
            t_tx_first = now_ms()
            for ch in chunks:
                await stream.send_audio_chunk(ch)
                await asyncio.sleep(0.085)  # ~1.0x real-time pacing
            await stream.end_sequence()
            t_utter_end = now_ms()

            # Wait for tail playback to finish cleanly
            await asyncio.sleep(1.6)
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
                notes=f"anam_passthrough_24k|onset={onset}",
            )
            out_tel.parent.mkdir(parents=True, exist_ok=True)
            out_tel.write_text(json.dumps(tel.summarize(include_pts=(task_name == "long_180s")), indent=2), encoding="utf-8")
            ledger.mark_done(f"{task_name}:{cid}", out_mp4, billed_est_s=dur_s + 2.0, meta={"width": enc["width"], "height": enc["height"]})
            await asyncio.sleep(0.4)

        stop_evt.set()
        await pump_task

    budget.charge(time.monotonic() - t_sess_start)


async def run_fullstack_listening_case(
    api_key: str,
    avatar_id: str,
    face_id: str,
    user_wav: Path,
    out_mp4: Path,
    out_tel: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = "cara-4.1",
) -> None:
    """Stream user speech via native `session.send_user_audio(...)` with locked silent-listener prompt."""
    import anam

    key = f"listening:{face_id}"
    if ledger.is_done(key, out_mp4):
        return
    pcm16, dur_s = resample_wav_to_pcm16(user_wav, 16000)
    budget.check_before_next(dur_s + 8.0, key)

    cfg = anam.PersonaConfig(
        name=f"listen_{face_id}",
        avatar_id=avatar_id,
        avatar_model=avatar_model,
        system_prompt=SILENT_LISTENER_PROMPT_ZH,
        language_code="zh",
        enable_audio_passthrough=False,
        max_session_length_seconds=int(dur_s + 60),
    )
    client = anam.AnamClient(api_key=api_key, persona_config=cfg)
    t_sess_start = time.monotonic()

    async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
        recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
        stop_evt = asyncio.Event()
        pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))
        await asyncio.sleep(2.0)

        # Align video t=0 strictly to user WAV t=0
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
        task="listening_126s",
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
    budget.charge(time.monotonic() - t_sess_start)


async def run_e2e_conv_turns(
    api_key: str,
    avatar_id: str,
    prompts: list[dict[str, Any]],
    kit_dir: Path,
    out_dir: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    avatar_model: str = "cara-4.1",
) -> None:
    import anam

    cfg = anam.PersonaConfig(
        name="eval_e2e_zh",
        avatar_id=avatar_id,
        avatar_model=avatar_model,
        system_prompt=E2E_SYSTEM_PROMPT_ZH,
        language_code="zh",
        enable_audio_passthrough=False,
        max_session_length_seconds=540,
    )
    client = anam.AnamClient(api_key=api_key, persona_config=cfg)
    assistant_texts: list[str] = []

    @client.on(anam.AnamEvent.MESSAGE_RECEIVED)
    async def _on_msg(msg: Any) -> None:
        role = str(getattr(msg, "role", "")).lower()
        content = str(getattr(msg, "content", "") or "")
        if "persona" in role or "assistant" in role:
            assistant_texts.append(content)

    log_path = out_dir / "e2e_conv/e2e_conv_log.jsonl"
    t_sess_start = time.monotonic()

    async with client.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as session:
        recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
        stop_evt = asyncio.Event()
        pump_task = asyncio.create_task(pump_anam_frames(session, recorder, stop_evt))
        await asyncio.sleep(2.0)

        for p in prompts:
            cid = p["case_id"]
            out_mp4 = out_dir / f"e2e_conv/{cid}.mp4"
            out_tel = out_dir / f"e2e_conv/telemetry/{cid}.json"
            if ledger.is_done(f"e2e:{cid}", out_mp4):
                continue
            wav_p = kit_dir / p["audio_relpath"]
            pcm16, dur_s = resample_wav_to_pcm16(wav_p, 16000)
            budget.check_before_next(dur_s + 20.0, f"e2e:{cid}")

            recorder.reset()
            prev_n = len(assistant_texts)
            t_tx = now_ms()
            for i, ch in enumerate(slice_pcm_chunks(pcm16, 16000, 40)):
                session.send_user_audio(ch, sample_rate=16000, num_channels=1)
                await asyncio.sleep(0.038)
            t_utter_end = now_ms()

            # Wait up to 14s for assistant audio reply + trailing silence
            await asyncio.sleep(10.0)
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
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "case_id": cid,
                    "prompt_text": p["text"],
                    "assistant_text": reply_txt,
                    "interrupted": False,
                    "t_utterance_end_ms": round(t_utter_end, 2),
                    "t_first_audio_ms": onset["t_rx_audio_onset_ms"],
                }, ensure_ascii=False) + "\n")
            ledger.mark_done(f"e2e:{cid}", out_mp4, billed_est_s=dur_s + 10.0)

        stop_evt.set()
        await pump_task

    budget.charge(time.monotonic() - t_sess_start)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    kit = args.kit_dir
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(kit, args.tier)
    f2f_items = [(cid, 20.1) for cid in f2f_ids]
    f2f_sessions = chunk_cases_by_duration(f2f_items, max_session_s=510.0, gap_s=2.0, warmup_overhead_s=20.0)
    se_spk, se_lst = load_streameval_cases(kit, args.tier) if args.tier in ("compact", "full") else ([], [])
    return {
        "platform": "anam",
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "sdk": "anam==0.17.0 (native Passthrough 24kHz + native Full-Stack send_user_audio 16kHz)",
        "f2f_cases": len(f2f_ids),
        "f2f_sessions_under_10m_cap": len(f2f_sessions),
        "e2e_prompts": 1 if args.mode == "smoke" else len(load_e2e_prompts(kit, "zh", args.tier)),
        "listening_cases": 1 if args.mode == "smoke" else (2 if args.tier == "compact" else 5),
        "streameval_cases": f"{len(se_spk)} speaking + {len(se_lst)} listening" if se_spk else "skipped in core",
        "barge_in_trials": 0 if args.mode == "smoke" else 3,
        "long_180s": args.mode == "prod",
        "est_minutes": (
            "2 min (Free $0)"
            if args.mode == "smoke"
            else (
                "22–25 min (1–2 Free accounts $0; or Starter $12 if 180s capped)"
                if args.tier == "compact"
                else ("45–55 min (2–3 Free accounts)" if args.tier == "core" else "75–95 min (4 Free accounts)")
            )
        ),
    }


async def async_main(args: argparse.Namespace) -> None:
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    net = check_clean_network(ANAM_API_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {ANAM_API_HOST} directly!")

    api_key = os.environ.get("ANAM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANAM_API_KEY env var.")

    init_submission_skeleton(
        args.out_dir, "anam", "custom",
        "$49/mo Explorer (250m)" if args.mode == "prod" else "$0 Free Smoke",
        "cloud_api", args.tier,
    )
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)

    portrait_main = args.kit_dir / "stimuli/portraits/portrait_main.png"
    main_avatar_id = args.avatar_id or await upload_anam_avatar(api_key, portrait_main, "eval_portrait_main")
    print(f"[ANAM] main_avatar_id={main_avatar_id}")

    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}

    # T1: F2F Passthrough (chunked strictly < 510s per session!)
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    if args.f2f_range and "-" in args.f2f_range:
        lo, hi = [int(x) for x in args.f2f_range.split("-", 1)]
        f2f_ids = f2f_ids[max(0, lo - 1):hi]
    if "t1" in sel_tasks:
        f2f_items = [(cid, 20.1) for cid in f2f_ids]
        for s_idx, batch_ids in enumerate(chunk_cases_by_duration(f2f_items, max_session_s=510.0)):
            print(f"[T1] Session {s_idx + 1}: {len(batch_ids)} clips ({batch_ids[0]}..{batch_ids[-1]})")
            batch = [
                (
                    cid,
                    args.kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav",
                    args.out_dir / f"f2f_100/{cid}.mp4",
                    args.out_dir / f"f2f_100/telemetry/{cid}.json",
                )
                for cid in batch_ids
            ]
            await run_passthrough_batch(api_key, main_avatar_id, batch, "f2f_passthrough", net["wan_rtt_ms"], budget, ledger)

    # T2: E2E Conversation (Full-Stack native send_user_audio)
    prompts = load_e2e_prompts(args.kit_dir, "zh", args.tier)
    if "t2" in sel_tasks:
        await run_e2e_conv_turns(
            api_key, main_avatar_id, prompts[:1] if args.mode == "smoke" else prompts,
            args.kit_dir, args.out_dir, net["wan_rtt_ms"], budget, ledger,
        )

    if args.mode == "smoke":
        # 1 short 30s listening smoke test
        await run_fullstack_listening_case(
            api_key, main_avatar_id, "p1_smoke",
            args.kit_dir / "stimuli/audio/e2e_zh_01.wav",
            args.out_dir / "listening_5x126s/p1_smoke.mp4",
            args.out_dir / "listening_5x126s/telemetry/p1_smoke.json",
            net["wan_rtt_ms"], budget, ledger,
        )
        print(f"[SMOKE PASS] Anam Phase 0 completed! Total est billed: {ledger.total_billed_min()} min.")
        return

    # T4: Listening (compact: p1..p2 custom faces; full/core: p1..p5 custom faces)
    if "t4" in sel_tasks:
        listen_n = 2 if args.tier == "compact" else 5
        for i in range(1, listen_n + 1):
            face_png = args.kit_dir / f"stimuli/portraits/five_faces/p{i}.png"
            av_id = await upload_anam_avatar(api_key, face_png, f"eval_listen_p{i}")
            await run_fullstack_listening_case(
                api_key, av_id, f"p{i}",
                args.kit_dir / "stimuli/audio/listen_user_126s_16k.wav",
                args.out_dir / f"listening_5x126s/p{i}.mp4",
                args.out_dir / f"listening_5x126s/telemetry/p{i}.json",
                net["wan_rtt_ms"], budget, ledger,
            )

    # T5: Barge-In (1s / 2s / 5s) via native session.send_user_audio
    if "t5" in sel_tasks:
        import anam

        bi_trials: list[TurnTelemetry] = []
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
            cfg_bi = anam.PersonaConfig(
                name=f"eval_{cid}", avatar_id=main_avatar_id, avatar_model="cara-4.1",
                system_prompt=E2E_SYSTEM_PROMPT_ZH, language_code="zh", enable_audio_passthrough=False,
                max_session_length_seconds=180,
            )
            cli_bi = anam.AnamClient(api_key=api_key, persona_config=cfg_bi)
            t_bi0 = time.monotonic()
            async with cli_bi.connect(anam.SessionOptions(video_quality="high", enable_session_replay=False)) as sess_bi:
                rec_bi = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=24000)
                stop_bi = asyncio.Event()
                p_bi = asyncio.create_task(pump_anam_frames(sess_bi, rec_bi, stop_bi))
                await asyncio.sleep(1.5)
                t_req = now_ms()
                for ch in slice_pcm_chunks(pcm_trig, 16000, 40):
                    sess_bi.send_user_audio(ch, sample_rate=16000, num_channels=1)
                    await asyncio.sleep(0.038)
                t_trig_end = now_ms()
                t_asst_onset = None
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    o = detect_warm_onset(rec_bi.video_frames, rec_bi.audio_chunks, t_trig_end)
                    if o["t_rx_audio_onset_ms"] is not None:
                        t_asst_onset = o["t_rx_audio_onset_ms"]
                        break
                    await asyncio.sleep(0.1)
                await asyncio.sleep(delay_s)
                t_int_start = now_ms()
                for ch in slice_pcm_chunks(pcm_int, 16000, 40):
                    sess_bi.send_user_audio(ch, sample_rate=16000, num_channels=1)
                    await asyncio.sleep(0.038)
                t_int_end = now_ms()
                await asyncio.sleep(6.0)
                t_clip_end = now_ms()
                stop_bi.set()
                await p_bi
            budget.charge(time.monotonic() - t_bi0)
            enc_bi = rec_bi.finalize_mp4(out_mp4, trim_start_ms=t_trig_end, trim_end_ms=t_clip_end)
            m_bi = measure_bargein_from_rx(rec_bi.audio_chunks, t_int_start, t_int_end)
            bi_trials.append(TurnTelemetry(
                case_id=cid, task="barge_in", system_id="anam",
                t_request_sent_ms=t_req, t_utterance_end_ms=t_trig_end,
                t_first_audio_ms=t_asst_onset, chunk_s=None, wan_rtt_ms=net["wan_rtt_ms"],
                frame_pts_ms=enc_bi["unique_pts_ms"], av_drift_ms=enc_bi["av_drift_ms"],
                bargein_delay_s=delay_s, t_interrupt_sent_ms=t_int_start,
                t_interrupt_utterance_end_ms=t_int_end,
                t_assistant_stop_ms=m_bi["t_assistant_stop_ms"],
                t_next_reply_first_audio_ms=m_bi["t_next_reply_first_audio_ms"],
                graceful=m_bi["graceful"], echo_self_trigger_count=m_bi["echo_self_trigger_count"],
                notes="client_perceived_webrtc_stop",
            ))
            ledger.mark_done(f"barge_in:{cid}", out_mp4, billed_est_s=time.monotonic() - t_bi0)
        write_bargein_report(args.out_dir / "barge_in/barge_in_report.json", bi_trials)

    # T6: Long-180s
    if "t6" in sel_tasks:
        await run_passthrough_batch(
            api_key, main_avatar_id,
            [(
                "long_180s_zh",
                args.kit_dir / "stimuli/audio/long_180s_zh_16k.wav",
                args.out_dir / "long_180s/long_180s_zh.mp4",
                args.out_dir / "long_180s/telemetry_180s.json",
            )],
            "long_180s", net["wan_rtt_ms"], budget, ledger,
        )

    # T3: StreamEval (compact: 6 speaking + 6 listening custom portraits; full: 55 custom portraits)
    if args.tier in ("compact", "full") and "t3" in sel_tasks:
        speaking, listening = load_streameval_cases(args.kit_dir, args.tier)
        for row in speaking:
            cid = row["case_id"].replace(".", "_")
            av_id = await upload_anam_avatar(api_key, args.kit_dir / row["portrait_relpath"], f"se_{cid}")
            wav_p = args.kit_dir / row["audio_relpaths"][0]
            await run_passthrough_batch(
                api_key, av_id,
                [(cid, wav_p, args.out_dir / f"streameval_human55/{cid}.mp4", args.out_dir / f"streameval_human55/telemetry/{cid}.json")],
                "streameval", net["wan_rtt_ms"], budget, ledger,
            )
        for row in listening:
            cid = row["case_id"].replace(".", "_")
            av_id = await upload_anam_avatar(api_key, args.kit_dir / row["portrait_relpath"], f"se_{cid}")
            wav_p = args.kit_dir / row["audio_relpaths"][0]
            await run_fullstack_listening_case(
                api_key, av_id, cid, wav_p,
                args.out_dir / f"streameval_human55/{cid}.mp4",
                args.out_dir / f"streameval_human55/telemetry/{cid}.json",
                net["wan_rtt_ms"], budget, ledger,
            )

    print(f"[DONE] Anam {args.mode}/{args.tier} finished. Total est billed: {ledger.total_billed_min()} min.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Anam Cara-4.1 Headless Zero-Waste Runner")
    ap.add_argument("--mode", choices=["smoke", "prod"], default="smoke")
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="full")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t1,t2,t3,t4,t5,t6 or all")
    ap.add_argument("--f2f-range", default="", help="Optional 1-indexed inclusive slice of F2F cases, e.g. 1-15")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--avatar-id", default=None, help="Optional pre-uploaded Anam avatarId")
    ap.add_argument("--max-budget-min", type=float, default=120.0)
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
