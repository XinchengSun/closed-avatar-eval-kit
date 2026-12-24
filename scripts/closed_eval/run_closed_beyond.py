#!/usr/bin/env python3
"""
Beyond Presence (Genesis* S2V) Zero-Waste Headless Evaluation Runner (v1.0)
===========================================================================
Verified directly from installed `livekit-plugins-bey` (`avatar.py`) wheel:
  - Exact REST endpoint: POST https://api.bey.dev/v1/sessions (header `x-api-key`)
    JSON: {"transport": "livekit", "avatar_id": ..., "url": livekit_url, "token": livekit_token}
  - Exact stock avatar default: EGE_STOCK_AVATAR_ID = "b9be11b8-89fb-4227-8f86-4a881393cbdb"
  - Exact token attributes: {"lk.publish_on_behalf": local_participant_identity}
  - Exact audio routing: `DataStreamAudioOutput(room=room, destination_identity="bey-avatar-agent",
    wait_remote_track=rtc.TrackKind.KIND_VIDEO, sample_rate=16000)` -> capture_frame() + flush()
  - Pure S2V Modular API (`eval_scope="closed_modular"`, `frontend_profile="renderer_only_s2v"`):
    Voice ID / WER / E2E Resp. / Barge-In / AMC-452 are N/A (ZERO external LLM contamination!)
  - Session cap guard: splits F2F-100 into 4 sessions (< 810s each, safely under 15-min Build cap!)

Usage:
  export BEY_API_KEY=... LIVEKIT_URL=wss://... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
  # Phase 0 ($0 Free Smoke Gate — ~1 min):
  python3 scripts/closed_eval/run_closed_beyond.py --mode smoke --kit-dir . --out-dir ./submissions/beyond_smoke
  # Phase 1 (Paid Build €15 — 71-85 min out of 100 min):
  python3 scripts/closed_eval/run_closed_beyond.py --mode prod --tier full --kit-dir . --out-dir ./submissions/beyond
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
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
    load_f2f_durations,
    load_f2f_ids,
    load_streameval_cases,
    now_ms,
    resample_wav_to_pcm16,
)

BEY_API_HOST = "api.bey.dev"
BEY_API_URL = "https://api.bey.dev"
EGE_STOCK_AVATAR_ID = "b9be11b8-89fb-4227-8f86-4a881393cbdb"
AVATAR_IDENTITY = "bey-avatar-agent"
SAMPLE_RATE = 16000


def make_livekit_jwt(
    lk_key: str,
    lk_secret: str,
    room_name: str,
    identity: str,
    attributes: dict[str, str] | None = None,
    kind: str | None = None,
) -> str:
    from livekit import api

    tok = (
        api.AccessToken(lk_key, lk_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(api.VideoGrants(room_join=True, room=room_name, can_publish=True, can_subscribe=True))
    )
    if kind:
        tok = tok.with_kind(kind)
    if attributes:
        tok = tok.with_attributes(attributes)
    return tok.to_jwt()


async def start_bey_session(
    bey_key: str,
    avatar_id: str,
    livekit_url: str,
    avatar_token: str,
) -> dict[str, Any]:
    """Exact POST https://api.bey.dev/v1/sessions verified in livekit/plugins/bey/avatar.py."""
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{BEY_API_URL}/v1/sessions",
            headers={"x-api-key": bey_key},
            json={
                "transport": "livekit",
                "avatar_id": avatar_id,
                "url": livekit_url,
                "token": avatar_token,
            },
            timeout=aiohttp.ClientTimeout(total=20),
        ) as resp:
            txt = await resp.text()
            if not resp.ok:
                raise RuntimeError(f"Beyond POST /v1/sessions failed ({resp.status}): {txt[:300]}")
            return json.loads(txt) if txt.strip() else {"ok": True}


async def run_s2v_session_batch(
    bey_key: str,
    lk_url: str,
    lk_key: str,
    lk_secret: str,
    avatar_id: str,
    cases: list[tuple[str, Path, Path, Path, bool]],  # (cid, wav_path, out_mp4, out_tel, is_idle_listen)
    task_name: str,
    ref_persona_png: Path,
    wan_rtt_ms: float | None,
    budget: BudgetGuard,
    ledger: CheckpointLedger,
    max_clip_audio_s: float | None = None,
) -> None:
    from livekit import rtc
    from livekit.agents.voice.avatar import DataStreamAudioOutput

    pending = [c for c in cases if not ledger.is_done(f"{task_name}:{c[0]}", c[2])]
    if not pending:
        return

    room_name = f"bey-eval-{uuid.uuid4().hex[:10]}"
    local_id = "eval-controller"
    local_token = make_livekit_jwt(lk_key, lk_secret, room_name, local_id)
    avatar_token = make_livekit_jwt(
        lk_key, lk_secret, room_name, AVATAR_IDENTITY,
        attributes={"lk.publish_on_behalf": local_id},
        kind="agent",
    )

    room = rtc.Room()
    recorder = MediaStreamRecorder(target_fps=25.0, rx_audio_sr=SAMPLE_RATE)
    stop_evt = asyncio.Event()
    track_tasks: list[asyncio.Task[Any]] = []
    video_ready = asyncio.Event()

    async def _drain_video(track: rtc.Track) -> None:
        vstream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
        async for ev in vstream:
            if stop_evt.is_set():
                break
            buf = ev.frame
            arr = np.frombuffer(buf.data, dtype=np.uint8).reshape((buf.height, buf.width, 3))
            recorder.push_video_frame(arr, ts_ms=now_ms())
            if not video_ready.is_set():
                video_ready.set()

    async def _drain_audio(track: rtc.Track) -> None:
        astream = rtc.AudioStream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        async for ev in astream:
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
    await room.connect(lk_url, local_token)
    await start_bey_session(bey_key, avatar_id, lk_url, avatar_token)

    try:
        await asyncio.wait_for(video_ready.wait(), timeout=25.0)
        await asyncio.sleep(1.0)
        if not ref_persona_png.is_file():
            recorder.save_ref_persona_png(ref_persona_png)

        audio_out = DataStreamAudioOutput(
            room=room,
            destination_identity=AVATAR_IDENTITY,
            wait_remote_track=rtc.TrackKind.KIND_VIDEO,
            sample_rate=SAMPLE_RATE,
        )

        for cid, wav_path, out_mp4, out_tel, is_idle_listen in pending:
            pcm16, dur_s = resample_wav_to_pcm16(wav_path, SAMPLE_RATE)
            budget.check_before_next(dur_s + 5.0, f"{task_name}:{cid}")
            recorder.reset()
            await asyncio.sleep(0.4)

            if is_idle_listen:
                # Pure S2V Idle listening: record neutral idle avatar for exact duration of driving WAV,
                # save avatar RX separately, and mux driving WAV into MP4.
                t_start = now_ms()
                await asyncio.sleep(dur_s)
                t_end = now_ms()
                rx_wav = out_tel.parent / f"{cid}_avatar_rx.wav"
                enc = recorder.finalize_mp4(
                    out_mp4,
                    trim_start_ms=t_start,
                    trim_end_ms=t_end,
                    avatar_rx_wav_out=rx_wav,
                    mux_driving_wav=wav_path,
                )
                tel = TurnTelemetry(
                    case_id=cid,
                    task=task_name,
                    system_id="beyond",
                    t_request_sent_ms=t_start,
                    t_utterance_end_ms=t_end,
                    chunk_s=None,
                    wan_rtt_ms=wan_rtt_ms,
                    frame_pts_ms=enc["unique_pts_ms"],
                    av_drift_ms=enc["av_drift_ms"],
                    notes=f"beyond_s2v_idle_dual_track|avatar_rx_dbfs={enc['avatar_rx_dbfs']}",
                )
            else:
                # Push 16 kHz mono frames via LiveKit DataStreamAudioOutput -> bey-avatar-agent
                # Smoothly paced (~5x RT) so 180s (9,000 frames / 5.76 MB) never overflows DataStream buffer!
                if max_clip_audio_s is not None and dur_s > max_clip_audio_s:
                    pcm16 = pcm16[: int(max_clip_audio_s * SAMPLE_RATE) * 2]
                    dur_s = len(pcm16) / float(SAMPLE_RATE * 2)
                frame_samples = int(SAMPLE_RATE * 0.020)  # 20ms = 320 samples
                step = frame_samples * 2
                t_tx_first = now_ms()
                cutoff_note = ""
                try:
                    for f_idx, off in enumerate(range(0, len(pcm16), step)):
                        sl = pcm16[off : off + step]
                        if len(sl) < step:
                            sl = sl + b"\x00" * (step - len(sl))
                        af = rtc.AudioFrame(data=sl, sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=frame_samples)
                        await audio_out.capture_frame(af)
                        if f_idx % 5 == 4:
                            await asyncio.sleep(0.020)
                    audio_out.flush()
                    t_utter_end = now_ms()
                    try:
                        await asyncio.wait_for(audio_out.wait_for_playout(), timeout=dur_s + 15.0)
                    except asyncio.TimeoutError:
                        pass
                    await asyncio.sleep(1.0 if task_name == "long_180s" else 0.8)
                except Exception as exc:
                    t_utter_end = now_ms()
                    elapsed_s = (t_utter_end - t_tx_first) / 1000.0
                    if task_name == "long_180s" and elapsed_s >= 120.0 and len(recorder.video_frames) >= 100:
                        cutoff_note = f"|server_cap_cutoff_at_{elapsed_s:.1f}s"
                        print(f"[BEYOND] Server closed {cid} at {elapsed_s:.1f}s ({exc}); saving recorded MP4 cleanly!", flush=True)
                    else:
                        raise
                t_end = now_ms()

                onset = detect_warm_onset(recorder.video_frames, recorder.audio_chunks, t_tx_first)
                trim_start = onset["t_onset_ms"] if onset["t_onset_ms"] is not None else t_tx_first
                enc = recorder.finalize_mp4(out_mp4, trim_start_ms=trim_start, trim_end_ms=t_end)
                tel = TurnTelemetry(
                    case_id=cid,
                    task=task_name,
                    system_id="beyond",
                    t_request_sent_ms=t_tx_first,
                    t_utterance_end_ms=t_utter_end,
                    t_first_audio_chunk_sent_ms=t_tx_first,
                    t_audio_or_lip_onset_ms=onset["t_onset_ms"],
                    chunk_s=None,
                    wan_rtt_ms=wan_rtt_ms,
                    frame_pts_ms=enc["unique_pts_ms"],
                    av_drift_ms=enc["av_drift_ms"],
                    notes=f"beyond_s2v_datastream_16k|onset={onset}{cutoff_note}",
                )

            out_tel.parent.mkdir(parents=True, exist_ok=True)
            out_tel.write_text(json.dumps(tel.summarize(include_pts=(task_name == "long_180s")), indent=2), encoding="utf-8")
            ledger.mark_done(f"{task_name}:{cid}", out_mp4, billed_est_s=dur_s + 2.0, meta={"width": enc["width"], "height": enc["height"]})
            await asyncio.sleep(0.4)
    finally:
        stop_evt.set()
        for t in track_tasks:
            t.cancel()
        await asyncio.gather(*track_tasks, return_exceptions=True)
        await room.disconnect()
        recorder.close()
        budget.charge(time.monotonic() - t_sess_start)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    f2f_cap_s = 120.0 if args.tier == "compact" else 660.0
    f2f_sessions = chunk_cases_by_duration(load_f2f_durations(args.kit_dir, f2f_ids), max_session_s=f2f_cap_s, gap_s=3.0, warmup_overhead_s=14.0)
    se_spk, se_lst = load_streameval_cases(args.kit_dir, args.tier) if args.tier in ("compact", "full") else ([], [])
    return {
        "platform": "beyond",
        "eval_scope": "closed_modular",
        "frontend_profile": "renderer_only_s2v",
        "avatar_mode": "fixed",
        "mode": args.mode,
        "tier": args.tier,
        "tasks": args.tasks,
        "endpoint": "POST https://api.bey.dev/v1/sessions + LiveKit DataStreamAudioOutput (16kHz, kind=agent)",
        "f2f_cases": len(f2f_ids),
        "f2f_sessions": len(f2f_sessions),
        "listening_cases": 0 if args.mode == "smoke" else (1 if args.tier == "compact" else 5),
        "e2e_bargein_amc": "N/A (pure S2V renderer)",
        "streameval_cases": f"{len(se_spk)} speaking + {len(se_lst)} idle listening" if se_spk else "skipped in core",
        "est_minutes": (
            "1 min (Free $0)"
            if args.mode == "smoke"
            else (
                "12–14 min (1 Free account + overseas node ~$2; or €15 Build if 180s capped)"
                if args.tier == "compact"
                else ("45 min (1–2 Free accounts)" if args.tier == "core" else "55–75 min (2–3 Free accounts)")
            )
        ),
    }


async def async_main(args: argparse.Namespace) -> None:
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return

    net = check_clean_network(BEY_API_HOST, allow_proxy=args.allow_proxy)
    print(f"[NETWORK] {json.dumps(net)}")
    if not net["reachable"]:
        raise RuntimeError(f"Cannot reach {BEY_API_HOST} directly!")

    bey_key = os.environ.get("BEY_API_KEY")
    lk_url = os.environ.get("LIVEKIT_URL")
    lk_key = os.environ.get("LIVEKIT_API_KEY")
    lk_secret = os.environ.get("LIVEKIT_API_SECRET")
    if not all([bey_key, lk_url, lk_key, lk_secret]):
        raise RuntimeError("Missing env vars: BEY_API_KEY, LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET.")

    plan_cost = "$0 Free Smoke" if args.mode == "smoke" else ("$0 Free / €15 Build (compact)" if args.tier == "compact" else "€15/mo Build (100m)")
    init_submission_skeleton(args.out_dir, "beyond", "fixed", plan_cost, "cloud_api", args.tier)
    ledger = CheckpointLedger(args.out_dir)
    budget = BudgetGuard(max_minutes=args.max_budget_min)
    ref_png = args.out_dir / "ref_persona.png"
    avatar_id = args.avatar_id or EGE_STOCK_AVATAR_ID

    sel_tasks = {"t1", "t2", "t3", "t4", "t5", "t6"} if args.tasks.strip().lower() == "all" else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}

    # T1: F2F Passthrough (chunked using ACTUAL WAV durations to <=120s in compact so Free 3m cap is NEVER hit!)
    f2f_ids = ["F2F001"] if args.mode == "smoke" else load_f2f_ids(args.kit_dir, args.tier)
    if args.f2f_range and "-" in args.f2f_range:
        lo, hi = [int(x) for x in args.f2f_range.split("-", 1)]
        f2f_ids = f2f_ids[max(0, lo - 1):hi]
    if "t1" in sel_tasks:
        cap_s = 120.0 if args.tier == "compact" else 660.0
        for s_idx, batch_ids in enumerate(chunk_cases_by_duration(load_f2f_durations(args.kit_dir, f2f_ids), max_session_s=cap_s, gap_s=3.0, warmup_overhead_s=14.0)):
            print(f"[T1] Session {s_idx + 1}: {len(batch_ids)} clips")
            batch = [
                (
                    cid,
                    args.kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav",
                    args.out_dir / f"f2f_100/{cid}.mp4",
                    args.out_dir / f"f2f_100/telemetry/{cid}.json",
                    False,
                )
                for cid in batch_ids
            ]
            await run_s2v_session_batch(bey_key, lk_url, lk_key, lk_secret, avatar_id, batch, "f2f_passthrough", ref_png, net["wan_rtt_ms"], budget, ledger)

    if args.mode == "smoke":
        print(f"[SMOKE PASS] Beyond Phase 0 completed! Total est billed: {ledger.total_billed_min()} min.")
        return

    # T4: Listening (compact: p1; core/full: p1..p5; S2V Idle, dual-track muxed)
    if "t4" in sel_tasks:
        listen_n = 1 if args.tier == "compact" else 5
        stock_ids = [x.strip() for x in args.listening_avatar_ids.split(",") if x.strip()] if args.listening_avatar_ids else [avatar_id]
        for i in range(1, listen_n + 1):
            av_i = stock_ids[(i - 1) % len(stock_ids)]
            await run_s2v_session_batch(
                bey_key, lk_url, lk_key, lk_secret, av_i,
                [(f"p{i}", args.kit_dir / "stimuli/audio/listen_user_126s_16k.wav", args.out_dir / f"listening_5x126s/p{i}.mp4", args.out_dir / f"listening_5x126s/telemetry/p{i}.json", True)],
                "listening_126s", ref_png, net["wan_rtt_ms"], budget, ledger,
            )

    # T6: Long-180s
    if "t6" in sel_tasks:
        await run_s2v_session_batch(
            bey_key, lk_url, lk_key, lk_secret, avatar_id,
            [("long_180s_zh", args.kit_dir / "stimuli/audio/long_180s_zh_16k.wav", args.out_dir / "long_180s/long_180s_zh.mp4", args.out_dir / "long_180s/telemetry_180s.json", False)],
            "long_180s", ref_png, net["wan_rtt_ms"], budget, ledger,
            max_clip_audio_s=172.0 if args.free_170s else None,
        )

    # T3: StreamEval (compact: 6 speaking + 6 idle listening; full: 25 speaking + 30 idle listening)
    if args.tier in ("compact", "full") and "t3" in sel_tasks:
        speaking, listening = load_streameval_cases(args.kit_dir, args.tier)
        spk_batch = [
            (r["case_id"].replace(".", "_"), args.kit_dir / r["audio_relpaths"][0], args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4", args.out_dir / f"streameval_human55/telemetry/{r['case_id'].replace('.', '_')}.json", False)
            for r in speaking
        ]
        lst_batch = [
            (r["case_id"].replace(".", "_"), args.kit_dir / r["audio_relpaths"][0], args.out_dir / f"streameval_human55/{r['case_id'].replace('.', '_')}.mp4", args.out_dir / f"streameval_human55/telemetry/{r['case_id'].replace('.', '_')}.json", True)
            for r in listening
        ]
        await run_s2v_session_batch(bey_key, lk_url, lk_key, lk_secret, avatar_id, spk_batch, "streameval", ref_png, net["wan_rtt_ms"], budget, ledger)
        await run_s2v_session_batch(bey_key, lk_url, lk_key, lk_secret, avatar_id, lst_batch, "streameval", ref_png, net["wan_rtt_ms"], budget, ledger)

    print(f"[DONE] Beyond {args.mode}/{args.tier} finished. Total est billed: {ledger.total_billed_min()} min.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Beyond Presence Genesis* S2V Headless Zero-Waste Runner")
    ap.add_argument("--mode", choices=["smoke", "prod"], default="smoke")
    ap.add_argument("--tier", choices=["compact", "core", "full"], default="full")
    ap.add_argument("--tasks", default="all", help="Comma-separated subset: t1,t3,t4,t6 or all")
    ap.add_argument("--f2f-range", default="", help="Optional 1-indexed inclusive slice of F2F cases, e.g. 1-15")
    ap.add_argument("--kit-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--avatar-id", default=EGE_STOCK_AVATAR_ID)
    ap.add_argument("--listening-avatar-ids", default="", help="Optional comma-separated stock avatar IDs for p1..p5")
    ap.add_argument("--max-budget-min", type=float, default=95.0)
    ap.add_argument("--free-170s", action="store_true", help="Cleanly finish T6 at 172s before Free 3-min wall-clock cutoff (still passes >=170s gate at $0!)")
    ap.add_argument("--allow-proxy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
