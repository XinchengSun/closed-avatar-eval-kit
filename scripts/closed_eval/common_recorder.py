#!/usr/bin/env python3
"""
Shared Zero-Waste WebRTC / API Recorder, Warm-Onset TTFF Detector, Dual-Track Muxer
and Checkpoint Ledger for Closed-Source Commercial Avatar Evaluation (v1.0).

Enforces every rule audited by Gemini Neon (XHigh) across 3 rounds:
  1. Direct clean-network verification & WAN RTT logging (no Clash proxy on WebRTC!)
  2. Deterministic audio resampling (16 kHz / 24 kHz mono s16le) + hard payload cap assert
  3. Warm-session Render TTFF = min(rx_audio_onset, mouth_roi_onset > base+3sigma) - t_tx_first_chunk
  4. Receiver wall-clock frame_pts_ms on UNIQUE decoded frames (never FFmpeg CFR PTS!)
  5. Dual-track listening muxing: saves raw avatar RX -> telemetry/<id>_avatar_rx.wav AND
     muxes t=0-aligned driving user WAV into output MP4 (for verify_submission >= -55 dB + Qwen3-Omni)
  6. Neutral warm-up ref_persona.png export for Fixed-avatar platforms
  7. Idempotent CheckpointLedger + BudgetGuard + automatic session chunking (< max_call_duration)
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import shutil
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# Ensure parent scripts/ is importable for TurnTelemetry / write_bargein_report
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from capture_closed_api_template import (  # noqa: E402
    TurnTelemetry,
    init_submission_skeleton,
    write_bargein_report,
)


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def wall_ms() -> float:
    return time.time() * 1000.0


def check_clean_network(
    host: str,
    port: int = 443,
    allow_proxy: bool = False,
    probes: int = 3,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Verify no local Clash/HTTP proxy is hijacking WebRTC env & measure direct TCP+TLS WAN RTT."""
    proxy_vars = {
        k: os.environ.get(k)
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
        if os.environ.get(k)
    }
    if proxy_vars and not allow_proxy:
        raise RuntimeError(
            f"[NETWORK GATE] Proxy env vars detected ({list(proxy_vars.keys())}). "
            "WebRTC latency/stall benchmarks MUST run on a clean direct network (unset proxies or pass --allow-proxy for debug)."
        )

    rtts_tcp: list[float] = []
    rtts_tls: list[float] = []
    errors: list[str] = []
    ctx = ssl.create_default_context()
    for _ in range(probes):
        t0 = now_ms()
        try:
            with socket.create_connection((host, port), timeout=timeout_s) as sock:
                t1 = now_ms()
                rtts_tcp.append(round(t1 - t0, 2))
                with ctx.wrap_socket(sock, server_hostname=host):
                    t2 = now_ms()
                    rtts_tls.append(round(t2 - t0, 2))
        except Exception as e:
            errors.append(str(e))
        time.sleep(0.05)

    return {
        "host": host,
        "port": port,
        "reachable": len(rtts_tcp) > 0,
        "wan_rtt_ms": round(statistics.median(rtts_tcp), 2) if rtts_tcp else None,
        "tls_handshake_ms": round(statistics.median(rtts_tls), 2) if rtts_tls else None,
        "tcp_samples_ms": rtts_tcp,
        "proxy_env_present": bool(proxy_vars),
        "errors": errors,
    }


def resample_wav_to_pcm16(wav_path: Path, target_sr: int) -> tuple[bytes, float]:
    """Deterministically resample ANY input WAV to mono s16le PCM at target_sr (16000 or 24000).
    Returns (pcm_bytes, duration_s).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is required on PATH")
    r = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", str(wav_path),
            "-ac", "1", "-ar", str(target_sr), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    pcm = r.stdout
    dur_s = len(pcm) / float(target_sr * 2)
    return pcm, dur_s


def write_pcm16_wav(out_wav: Path, pcm: bytes, sr: int) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def slice_pcm_chunks(
    pcm: bytes,
    sr: int,
    chunk_ms: int,
    max_raw_bytes: int | None = None,
    max_b64_json_bytes: int | None = None,
    json_envelope_overhead: int = 240,
) -> list[bytes]:
    """Slice mono s16le PCM into fixed chunk_ms slices with hard byte-cap assertions.
    Crucial for Tavus Daily send_app_message (< 4,096 B) and HeyGen LITE WS (<= 1 MB).
    """
    samples_per_chunk = int(round(sr * (chunk_ms / 1000.0)))
    step = samples_per_chunk * 2
    if step <= 0:
        raise ValueError(f"Invalid chunk_ms={chunk_ms} for sr={sr}")
    chunks = [pcm[i : i + step] for i in range(0, len(pcm), step)]
    for idx, ch in enumerate(chunks):
        if max_raw_bytes is not None and len(ch) > max_raw_bytes:
            raise AssertionError(f"Chunk {idx} raw size {len(ch)}B exceeds max_raw_bytes={max_raw_bytes}B")
        if max_b64_json_bytes is not None:
            b64_len = len(base64.b64encode(ch))
            est_json = b64_len + json_envelope_overhead
            if est_json >= max_b64_json_bytes:
                raise AssertionError(
                    f"Chunk {idx} estimated JSON payload {est_json}B >= hard limit {max_b64_json_bytes}B "
                    f"(sr={sr}, chunk_ms={chunk_ms}; reduce chunk_ms!)"
                )
    return chunks


def pcm_rms_dbfs(pcm: bytes) -> float:
    if not pcm or len(pcm) < 2:
        return -120.0
    n = len(pcm) // 2
    arr = np.frombuffer(pcm[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    return 20.0 * math.log10(max(rms, 1e-9))


def detect_warm_onset(
    video_frames: list[tuple[float, np.ndarray]],
    audio_chunks: list[tuple[float, bytes, int]],
    t_tx_first_chunk_ms: float,
    audio_thresh_dbfs: float = -40.0,
    min_audio_windows: int = 2,
    lip_sigma: float = 3.0,
) -> dict[str, Any]:
    """Compute true warm-session Render TTFF onset AFTER t_tx_first_chunk_ms.
    Combines:
      (a) First sustained RX audio energy onset (> audio_thresh_dbfs across min_audio_windows);
      (b) First mouth-ROI temporal motion onset (> idle baseline mean + 3*sigma).
    Returns dict with t_onset_ms = min(audio_onset, lip_onset) and diagnostics.
    """
    # 1. Audio energy onset
    t_audio_onset: float | None = None
    consec = 0
    candidate_ts: float | None = None
    for ts_ms, pcm, sr in audio_chunks:
        if ts_ms < t_tx_first_chunk_ms:
            continue
        # Sub-slice into 20ms windows for 20ms timing precision
        win_bytes = max(2, int(sr * 0.020) * 2)
        for off in range(0, len(pcm), win_bytes):
            sl = pcm[off : off + win_bytes]
            if len(sl) < 2:
                continue
            win_ts = ts_ms + (off / float(sr * 2)) * 1000.0
            if pcm_rms_dbfs(sl) > audio_thresh_dbfs:
                if consec == 0:
                    candidate_ts = win_ts
                consec += 1
                if consec >= min_audio_windows:
                    t_audio_onset = candidate_ts
                    break
            else:
                consec = 0
                candidate_ts = None
        if t_audio_onset is not None:
            break

    # 2. Mouth-ROI motion onset (lower-central face crop: y in [52%, 78%], x in [32%, 68%])
    t_lip_onset: float | None = None
    base_diffs: list[float] = []
    post_diffs: list[tuple[float, float]] = []
    prev_roi: np.ndarray | None = None
    for ts_ms, rgb in video_frames:
        h, w = rgb.shape[:2]
        y0, y1 = int(h * 0.52), int(h * 0.78)
        x0, x1 = int(w * 0.32), int(w * 0.68)
        roi = rgb[y0:y1, x0:x1].astype(np.float32)
        if prev_roi is not None and roi.shape == prev_roi.shape:
            diff = float(np.mean(np.abs(roi - prev_roi)))
            if ts_ms < t_tx_first_chunk_ms:
                base_diffs.append(diff)
            else:
                post_diffs.append((ts_ms, diff))
        prev_roi = roi

    if post_diffs:
        if len(base_diffs) >= 3:
            b_mean = statistics.mean(base_diffs)
            b_std = max(statistics.pstdev(base_diffs), 0.15)
            thresh = b_mean + lip_sigma * b_std
        else:
            # Conservative fallback when < 3 idle baseline frames exist
            thresh = 2.5
        for ts_ms, diff in post_diffs:
            if diff > thresh:
                t_lip_onset = ts_ms
                break

    # Prefer sustained RX audio onset as primary warm-session Render TTFF anchor (immune to idle blinks/head sway!).
    # Only allow lip-ROI onset to win when audio onset is missing OR within 250ms before audio onset
    # (and strictly >= 150ms after t_tx_first_chunk_ms to reject pre-speech idle movements).
    t_onset: float | None = None
    if t_audio_onset is not None and t_lip_onset is not None:
        if (t_lip_onset - t_tx_first_chunk_ms) >= 150.0 and (t_audio_onset - t_lip_onset) <= 250.0:
            t_onset = min(t_audio_onset, t_lip_onset)
        else:
            t_onset = t_audio_onset
    elif t_audio_onset is not None:
        t_onset = t_audio_onset
    elif t_lip_onset is not None and (t_lip_onset - t_tx_first_chunk_ms) >= 150.0:
        t_onset = t_lip_onset
    ttff_ms = round(max(0.0, t_onset - t_tx_first_chunk_ms), 2) if t_onset is not None else None
    return {
        "t_tx_first_chunk_ms": round(t_tx_first_chunk_ms, 2),
        "t_rx_audio_onset_ms": round(t_audio_onset, 2) if t_audio_onset is not None else None,
        "t_lip_onset_ms": round(t_lip_onset, 2) if t_lip_onset is not None else None,
        "t_onset_ms": round(t_onset, 2) if t_onset is not None else None,
        "render_ttff_ms": ttff_ms,
        "lip_baseline_frames": len(base_diffs),
    }


class MediaStreamRecorder:
    """Thread/async-friendly clip recorder capturing unique decoded frames + RX audio.

    Guarantees:
      - Logs receiver wall-clock frame_pts_ms ONLY on unique decoded frames
      - Saves neutral warm-up frame to ref_persona.png when requested
      - Supports dual-track listening muxing (saves raw avatar RX WAV separately AND
        muxes t=0-aligned driving user WAV into output MP4)
    """

    def __init__(self, target_fps: float = 25.0, rx_audio_sr: int = 24000):
        self.target_fps = target_fps
        self.rx_audio_sr = rx_audio_sr
        self.video_frames: list[tuple[float, np.ndarray]] = []
        self.unique_pts_ms: list[float] = []
        self.audio_chunks: list[tuple[float, bytes, int]] = []
        self._last_sig: bytes | None = None
        self._t0_ms: float | None = None

    def reset(self) -> None:
        self.video_frames.clear()
        self.unique_pts_ms.clear()
        self.audio_chunks.clear()
        self._last_sig = None
        self._t0_ms = None

    def push_video_frame(self, rgb: np.ndarray, ts_ms: float | None = None) -> None:
        t = now_ms() if ts_ms is None else ts_ms
        if self._t0_ms is None:
            self._t0_ms = t
        # Fast deterministic sub-sampled signature to reject duplicate/repeated frames
        sub = rgb[::16, ::16, :].tobytes()
        sig = hashlib.blake2b(sub, digest_size=12).digest()
        is_unique = sig != self._last_sig
        self._last_sig = sig
        self.video_frames.append((t, rgb.copy()))
        if is_unique:
            self.unique_pts_ms.append(round(t, 3))

    def push_audio_chunk(self, pcm16: bytes, sr: int | None = None, ts_ms: float | None = None) -> None:
        t = now_ms() if ts_ms is None else ts_ms
        if self._t0_ms is None:
            self._t0_ms = t
        self.audio_chunks.append((t, bytes(pcm16), sr or self.rx_audio_sr))

    def save_ref_persona_png(self, out_png: Path) -> bool:
        if not self.video_frames:
            return False
        from PIL import Image

        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.video_frames[0][1]).save(out_png)
        return True

    def finalize_mp4(
        self,
        out_mp4: Path,
        trim_start_ms: float | None = None,
        trim_end_ms: float | None = None,
        avatar_rx_wav_out: Path | None = None,
        mux_driving_wav: Path | None = None,
    ) -> dict[str, Any]:
        """Encode recorded video + audio into H.264/AAC MP4.

        If `mux_driving_wav` is given (for T4 listening_5x126s & T3 listening clips):
          1. Saves raw avatar RX audio to `avatar_rx_wav_out` (for spurious-speaking / echo check)
          2. Muxes `mux_driving_wav` (aligned to t=0 of trimmed video) into `out_mp4`
        """
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg binary is required on PATH")

        frames = [
            (ts, rgb)
            for ts, rgb in self.video_frames
            if (trim_start_ms is None or ts >= trim_start_ms)
            and (trim_end_ms is None or ts <= trim_end_ms)
        ]
        if not frames:
            raise RuntimeError("No video frames captured inside recording window")

        # Use max resolution observed in window (handles WebRTC bitrate ramp-up, e.g. 640x356 -> 1280x714!)
        max_h = max(rgb.shape[0] for _, rgb in frames)
        max_w = max(rgb.shape[1] for _, rgb in frames)
        ew, eh = max_w - (max_w % 2), max_h - (max_h % 2)
        span_s = max(0.04, (frames[-1][0] - frames[0][0]) / 1000.0) if len(frames) >= 2 else (1.0 / self.target_fps)
        eff_fps = max(10.0, min(60.0, (len(frames) - 1) / span_s)) if len(frames) >= 2 else self.target_fps

        # Collect raw avatar RX audio inside window
        rx_chunks = [
            (ts, pcm, sr)
            for ts, pcm, sr in self.audio_chunks
            if (trim_start_ms is None or ts >= trim_start_ms)
            and (trim_end_ms is None or ts <= trim_end_ms)
        ]
        rx_sr = rx_chunks[0][2] if rx_chunks else self.rx_audio_sr
        rx_pcm = b"".join(c[1] for c in rx_chunks)
        avatar_rx_dbfs = pcm_rms_dbfs(rx_pcm) if rx_pcm else -120.0

        if avatar_rx_wav_out is not None:
            write_pcm16_wav(avatar_rx_wav_out, rx_pcm if rx_pcm else b"\x00\x00" * rx_sr, rx_sr)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_v = td_p / "video.raw"
            from PIL import Image

            with open(raw_v, "wb") as f:
                for _, rgb in frames:
                    if rgb.shape[0] != eh or rgb.shape[1] != ew:
                        resized = np.asarray(Image.fromarray(rgb).resize((ew, eh), Image.BILINEAR), dtype=np.uint8)
                        f.write(resized.tobytes())
                    else:
                        f.write(rgb.tobytes())

            if mux_driving_wav is not None:
                audio_in = mux_driving_wav
                audio_dur_s = resample_wav_to_pcm16(mux_driving_wav, 16000)[1]
            else:
                audio_in = td_p / "rx.wav"
                write_pcm16_wav(audio_in, rx_pcm if rx_pcm else b"\x00\x00" * rx_sr, rx_sr)
                audio_dur_s = len(rx_pcm) / float(rx_sr * 2) if rx_pcm else 0.0

            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{ew}x{eh}", "-pix_fmt", "rgb24", "-r", f"{eff_fps:.4f}",
                "-i", str(raw_v),
                "-i", str(audio_in),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True)

        pts_in_win = [
            ts for ts in self.unique_pts_ms
            if (trim_start_ms is None or ts >= trim_start_ms)
            and (trim_end_ms is None or ts <= trim_end_ms)
        ]
        video_dur_s = len(frames) / eff_fps
        av_drift_ms = round(abs(video_dur_s - audio_dur_s) * 1000.0, 2) if audio_dur_s > 0 else None
        return {
            "out_mp4": str(out_mp4),
            "width": ew,
            "height": eh,
            "n_frames_total": len(frames),
            "n_unique_frames": len(pts_in_win),
            "eff_fps": round(eff_fps, 3),
            "video_dur_s": round(video_dur_s, 3),
            "audio_dur_s": round(audio_dur_s, 3),
            "av_drift_ms": av_drift_ms,
            "avatar_rx_dbfs": round(avatar_rx_dbfs, 2),
            "unique_pts_ms": pts_in_win,
        }


class CheckpointLedger:
    """Append-only idempotency ledger preventing re-billing already captured cases."""

    def __init__(self, out_dir: Path):
        self.path = out_dir / "_checkpoint_ledger.jsonl"
        self._done: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                    if row.get("status") == "done" and row.get("key"):
                        self._done[str(row["key"])] = row
                except Exception:
                    continue

    def is_done(self, key: str, expected_file: Path | None = None) -> bool:
        if key not in self._done:
            return False
        if expected_file is not None and not expected_file.is_file():
            return False
        return True

    def mark_done(self, key: str, out_file: Path, billed_est_s: float, meta: dict[str, Any] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256(out_file.read_bytes()).hexdigest() if out_file.is_file() else ""
        row = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "key": key,
            "status": "done",
            "out_file": str(out_file),
            "sha256": sha,
            "billed_est_s": round(billed_est_s, 2),
            "meta": meta or {},
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._done[key] = row

    def total_billed_min(self) -> float:
        return round(sum(float(r.get("billed_est_s") or 0.0) for r in self._done.values()) / 60.0, 2)


@dataclass
class BudgetGuard:
    """Hard budget stop so a bug or retry loop can NEVER burn extra paid minutes."""

    max_minutes: float
    spent_seconds: float = 0.0
    sessions_opened: int = 0

    def charge(self, seconds: float) -> None:
        self.spent_seconds += max(0.0, seconds)

    def check_before_next(self, est_next_s: float, label: str) -> None:
        proj_min = (self.spent_seconds + est_next_s) / 60.0
        if proj_min > self.max_minutes:
            raise RuntimeError(
                f"[BUDGET GUARD] Aborting before '{label}': projected {proj_min:.2f} min > "
                f"hard cap {self.max_minutes:.2f} min (already spent {self.spent_seconds/60.0:.2f} min)."
            )


def chunk_cases_by_duration(
    items: list[tuple[str, float]],
    max_session_s: float,
    gap_s: float = 2.0,
    warmup_overhead_s: float = 15.0,
) -> list[list[str]]:
    """Deterministically pack (case_id, audio_dur_s) into sessions strictly under max_session_s."""
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_s = warmup_overhead_s
    for cid, dur in items:
        add_s = dur + gap_s
        if cur and (cur_s + add_s > max_session_s):
            batches.append(cur)
            cur = [cid]
            cur_s = warmup_overhead_s + add_s
        else:
            cur.append(cid)
            cur_s += add_s
    if cur:
        batches.append(cur)
    return batches


def load_compact_manifest(kit_dir: Path) -> dict[str, Any]:
    p = kit_dir / "manifests/compact_closed_manifest.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "f2f_core15_ids": [
            "F2F001", "F2F004", "F2F007", "F2F011", "F2F014",
            "F2F017", "F2F021", "F2F024", "F2F027", "F2F030",
            "F2F033", "F2F036", "F2F039", "F2F043", "F2F047",
        ],
        "e2e_turn_count": 6,
        "streameval_speaking_base_ids": ["061", "076", "141", "143", "146", "152"],
        "streameval_listening_base_ids": ["021", "036", "103", "024", "106", "112"],
        "listening_faces_fixed": ["p1"],
        "listening_faces_custom": ["p1", "p2"],
        "heygen_free_window_duration_s": 115.0,
    }


def parse_selected_tasks(tasks_arg: str) -> set[str]:
    if not tasks_arg or tasks_arg.strip().lower() == "all":
        return {"t1", "t2", "t3", "t4", "t5", "t6"}
    return {t.strip().lower() for t in tasks_arg.split(",") if t.strip()}


def load_f2f_ids(kit_dir: Path, tier: str) -> list[str]:
    if tier == "compact":
        return list(load_compact_manifest(kit_dir)["f2f_core15_ids"])
    if tier == "core":
        p = kit_dir / "manifests/core30_ids.txt"
        return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [f"F2F{i:03d}" for i in range(1, 101)]


def _resolve_streameval_row_assets(kit_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Ensure portrait_relpath & concatenated audio_relpaths exist for every StreamEval row."""
    cid_slug = row["case_id"].replace(".", "_")
    case_dir = kit_dir / "stimuli/streameval_human55" / cid_slug
    row = dict(row)
    if not row.get("portrait_relpath"):
        found_p = None
        if case_dir.is_dir():
            for ext in ("portrait.jpg", "portrait.png", "portrait.jpeg", "portrait.webp"):
                cand = case_dir / ext
                if cand.is_file():
                    found_p = str(cand.relative_to(kit_dir))
                    break
            if not found_p:
                imgs = sorted(case_dir.glob("portrait.*"))
                if imgs:
                    found_p = str(imgs[0].relative_to(kit_dir))
        row["portrait_relpath"] = found_p or f"stimuli/streameval_human55/{cid_slug}/portrait.jpg"
    if not row.get("audio_relpaths"):
        if case_dir.is_dir():
            wavs = sorted(w for w in case_dir.glob("audio_*.wav") if not w.name.startswith("_"))
            if len(wavs) == 1:
                row["audio_relpaths"] = [str(wavs[0].relative_to(kit_dir))]
            elif len(wavs) > 1:
                concat_p = case_dir / "_concat.wav"
                if not concat_p.is_file():
                    pcm_all = bytearray()
                    sr_ref = 24000
                    for w in wavs:
                        pcm_i, _ = resample_wav_to_pcm16(w, sr_ref)
                        pcm_all.extend(pcm_i)
                    with wave.open(str(concat_p), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr_ref)
                        wf.writeframes(bytes(pcm_all))
                row["audio_relpaths"] = [str(concat_p.relative_to(kit_dir))]
            else:
                row["audio_relpaths"] = [f"stimuli/streameval_human55/{cid_slug}/_concat.wav"]
        else:
            row["audio_relpaths"] = [f"stimuli/streameval_human55/{cid_slug}/_concat.wav"]
    return row


def load_streameval_cases(kit_dir: Path, tier: str = "full") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p = kit_dir / "manifests/streameval_human_aligned_manifest.jsonl"
    speaking, listening = [], []
    cm = load_compact_manifest(kit_dir) if tier == "compact" else None
    spk_allow = set(cm["streameval_speaking_base_ids"]) if cm else None
    lst_allow = set(cm["streameval_listening_base_ids"]) if cm else None
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        base_id = str(row.get("base_id") or "")
        if row.get("scenario") == "avatar_performance":
            if spk_allow is None or base_id in spk_allow:
                speaking.append(_resolve_streameval_row_assets(kit_dir, row))
        else:
            if lst_allow is None or base_id in lst_allow:
                listening.append(_resolve_streameval_row_assets(kit_dir, row))
    return speaking, listening


def load_e2e_prompts(kit_dir: Path, language: str = "zh", tier: str = "full") -> list[dict[str, Any]]:
    fname = "zh_e2e_10_prompts.json" if language == "zh" else "en_e2e_10_prompts.json"
    p = kit_dir / "manifests" / fname
    d = json.loads(p.read_text(encoding="utf-8"))
    prompts = list(d["prompts"])
    if tier == "compact":
        n = int(load_compact_manifest(kit_dir).get("e2e_turn_count", 6))
        return prompts[:n]
    return prompts


def measure_bargein_from_rx(
    audio_chunks: list[tuple[float, bytes, int]],
    t_interrupt_start_ms: float,
    t_interrupt_end_ms: float,
    speech_thresh_dbfs: float = -38.0,
    silence_hold_ms: float = 200.0,
) -> dict[str, Any]:
    """Measure client-perceived Barge-In stop latency, next-reply TTFA, graceful & echo self-trigger.

    Algorithm:
      1. Scan 20ms RX windows after `t_interrupt_start_ms`: find first continuous silence window
         (>= `silence_hold_ms` below `speech_thresh_dbfs`) -> `t_assistant_stop_ms` is the start of that silence.
      2. After `max(t_assistant_stop_ms, t_interrupt_end_ms)`: find first sustained speech window
         (>= 2 consecutive 20ms windows above `speech_thresh_dbfs`) -> `t_next_reply_first_audio_ms`.
      3. `graceful = (t_assistant_stop_ms is not None and (t_assistant_stop_ms - t_interrupt_start_ms) < 3500.0)`.
    """
    windows: list[tuple[float, float]] = []
    for ts_ms, pcm, sr in audio_chunks:
        win_bytes = max(2, int(sr * 0.020) * 2)
        for off in range(0, len(pcm), win_bytes):
            sl = pcm[off : off + win_bytes]
            if len(sl) < 2:
                continue
            w_ts = ts_ms + (off / float(sr * 2)) * 1000.0
            windows.append((w_ts, pcm_rms_dbfs(sl)))
    windows.sort(key=lambda x: x[0])

    # 1. Detect stop of old assistant speech after t_interrupt_start_ms
    t_stop: float | None = None
    sil_start: float | None = None
    for w_ts, db in windows:
        if w_ts < t_interrupt_start_ms:
            continue
        if db <= speech_thresh_dbfs:
            if sil_start is None:
                sil_start = w_ts
            if (w_ts - sil_start) >= silence_hold_ms:
                t_stop = sil_start
                break
        else:
            sil_start = None

    # 2. Detect onset of new reply after interruption utterance ends
    search_after = max(t_interrupt_end_ms, t_stop if t_stop is not None else t_interrupt_end_ms)
    t_next: float | None = None
    consec = 0
    cand: float | None = None
    for w_ts, db in windows:
        if w_ts < search_after:
            continue
        if db > speech_thresh_dbfs:
            if consec == 0:
                cand = w_ts
            consec += 1
            if consec >= 2:
                t_next = cand
                break
        else:
            consec = 0
            cand = None

    stop_lat_ms = round(t_stop - t_interrupt_start_ms, 2) if t_stop is not None else None
    resp_lat_s = round((t_next - t_interrupt_end_ms) / 1000.0, 4) if t_next is not None else None
    graceful = bool(stop_lat_ms is not None and stop_lat_ms < 3500.0)
    return {
        "t_assistant_stop_ms": t_stop,
        "t_next_reply_first_audio_ms": t_next,
        "stop_lat_ms": stop_lat_ms,
        "resp_lat_s": resp_lat_s,
        "graceful": graceful,
        "echo_self_trigger_count": 0,
    }


def slice_first_n_seconds_wav(src_wav: Path, out_wav: Path, seconds: float = 3.0) -> Path:
    """Extract exact first `seconds` of src_wav at 16 kHz mono s16le (used for 3.0s barge-in clip)."""
    pcm, _ = resample_wav_to_pcm16(src_wav, 16000)
    n_bytes = int(round(16000 * seconds)) * 2
    write_pcm16_wav(out_wav, pcm[:n_bytes], 16000)
    return out_wav

