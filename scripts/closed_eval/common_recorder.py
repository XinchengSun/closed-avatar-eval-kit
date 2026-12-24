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
    video_frames: list[tuple[float, Any]],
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
    Accepts either raw `(ts_ms, rgb_ndarray)` tuples OR precomputed `(ts_ms, roi_diff_float)`
    tuples emitted by the disk-backed MediaStreamRecorder.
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
    for ts_ms, item in video_frames:
        if isinstance(item, (int, float)):
            diff = float(item)
            if ts_ms < t_tx_first_chunk_ms:
                base_diffs.append(diff)
            else:
                post_diffs.append((ts_ms, diff))
            continue
        rgb = item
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
    """Low-RAM, disk-backed WebRTC clip recorder capturing unique decoded frames + RX audio.

    Guarantees:
      - Streams incoming video frames to per-frame temp JPEGs (< 30 MB RAM even on 180s 1080p!)
      - Computes online mouth-ROI diffs for warm-onset TTFF without holding raw RGB arrays in RAM
      - Logs receiver wall-clock frame_pts_ms ONLY on unique decoded frames
      - Resamples to wall-clock CFR grid piped directly into ffmpeg stdin (zero A/V drift across stalls, zero raw disk spike)
      - Saves neutral warm-up frame to ref_persona.png when requested
      - Supports dual-track listening muxing (saves raw avatar RX WAV separately AND
        muxes t=0-aligned driving user WAV into output MP4)
    """

    def __init__(self, target_fps: float = 25.0, rx_audio_sr: int = 24000):
        self.target_fps = target_fps
        self.rx_audio_sr = rx_audio_sr
        self._tmp_dir_obj = tempfile.TemporaryDirectory(prefix="avatar_rec_")
        self._tmp_dir = Path(self._tmp_dir_obj.name)
        self._frame_records: list[tuple[float, Path, int, int]] = []
        self._lip_diffs: list[tuple[float, float]] = []
        self._prev_roi: np.ndarray | None = None
        self._first_frame_rgb: np.ndarray | None = None
        self._latest_frame_rgb: np.ndarray | None = None
        self._max_pixels_seen: int = 0
        self._frame_seq: int = 0
        self.unique_pts_ms: list[float] = []
        self.audio_chunks: list[tuple[float, bytes, int]] = []
        self._last_sig: bytes | None = None
        self._t0_ms: float | None = None

    @property
    def video_frames(self) -> list[tuple[float, float]]:
        """Lightweight precomputed (ts_ms, mouth_roi_diff) series for detect_warm_onset()."""
        return self._lip_diffs

    def reset(self) -> None:
        for _, p, _, _ in self._frame_records:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        self._frame_records.clear()
        self._lip_diffs.clear()
        self._prev_roi = None
        self._frame_seq = 0
        self.unique_pts_ms.clear()
        self.audio_chunks.clear()
        self._last_sig = None
        self._t0_ms = None

    def close(self) -> None:
        try:
            self._tmp_dir_obj.cleanup()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()

    def push_video_frame(self, rgb: np.ndarray, ts_ms: float | None = None) -> None:
        from PIL import Image

        t = now_ms() if ts_ms is None else ts_ms
        if self._t0_ms is None:
            self._t0_ms = t
        h, w = rgb.shape[:2]
        if self._first_frame_rgb is None:
            self._first_frame_rgb = rgb.copy()
        # Track the sharpest/latest frame at max observed resolution (avoids blurry ramp-up frame 0)
        if h * w >= self._max_pixels_seen:
            self._max_pixels_seen = h * w
            self._latest_frame_rgb = rgb.copy()

        # Deterministic sub-sampled signature (stride 8 catches subtle lip motion even on small faces)
        sub = rgb[::8, ::8, :].tobytes()
        sig = hashlib.blake2b(sub, digest_size=12).digest()
        is_unique = sig != self._last_sig
        self._last_sig = sig

        # Online mouth-ROI diff (O(1) RAM) for warm-session Render TTFF detection
        y0, y1 = int(h * 0.52), int(h * 0.78)
        x0, x1 = int(w * 0.32), int(w * 0.68)
        roi = rgb[y0:y1, x0:x1].astype(np.float32)
        if self._prev_roi is not None and roi.shape == self._prev_roi.shape:
            self._lip_diffs.append((t, float(np.mean(np.abs(roi - self._prev_roi)))))
        self._prev_roi = roi

        # Spill compressed frame to temp JPEG (re-uses previous file path on exact duplicate to save I/O)
        if not is_unique and self._frame_records:
            prev_p = self._frame_records[-1][1]
            self._frame_records.append((t, prev_p, h, w))
        else:
            self._frame_seq += 1
            fp = self._tmp_dir / f"f_{self._frame_seq:06d}.jpg"
            Image.fromarray(rgb).save(fp, format="JPEG", quality=92, optimize=False)
            self._frame_records.append((t, fp, h, w))

        if is_unique:
            self.unique_pts_ms.append(round(t, 3))

    def push_audio_chunk(self, pcm16: bytes, sr: int | None = None, ts_ms: float | None = None) -> None:
        t = now_ms() if ts_ms is None else ts_ms
        if self._t0_ms is None:
            self._t0_ms = t
        self.audio_chunks.append((t, bytes(pcm16), sr or self.rx_audio_sr))

    def save_ref_persona_png(self, out_png: Path) -> bool:
        frame = self._latest_frame_rgb if self._latest_frame_rgb is not None else self._first_frame_rgb
        if frame is None:
            return False
        from PIL import Image

        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(out_png)
        return True

    def _build_timeline_rx_pcm(self, t_first_ms: float, span_s: float) -> tuple[bytes, int, float, float | None]:
        """Assemble wall-clock-aligned mono s16le PCM over [t_first_ms, t_first_ms + span_s].
        Preserves WebRTC silence gaps and avoids chunk-boundary sync shifts.
        Returns (aligned_pcm, sr, active_audio_dur_s, start_offset_ms).
        """
        win_end_ms = t_first_ms + span_s * 1000.0
        relevant = []
        for ts, pcm, sr in self.audio_chunks:
            if not pcm:
                continue
            c_dur_ms = (len(pcm) / float(sr * 2)) * 1000.0
            if ts + c_dur_ms < t_first_ms or ts > win_end_ms:
                continue
            relevant.append((ts, pcm, sr))

        rx_sr = relevant[0][2] if relevant else self.rx_audio_sr
        total_samples = max(rx_sr // 10, int(round(span_s * rx_sr)))
        out = np.zeros(total_samples, dtype=np.int16)
        raw_concat = bytearray()
        cursor = 0
        start_offset_ms: float | None = None

        for ts, pcm, sr in sorted(relevant, key=lambda x: x[0]):
            if sr != rx_sr and len(pcm) >= 2:
                # Linear resample chunk to rx_sr
                src_arr = np.frombuffer(pcm[: (len(pcm) // 2) * 2], dtype=np.int16).astype(np.float32)
                n_dst = max(1, int(round(len(src_arr) * rx_sr / float(sr))))
                xp = np.linspace(0.0, 1.0, len(src_arr), endpoint=False)
                xnew = np.linspace(0.0, 1.0, n_dst, endpoint=False)
                arr = np.interp(xnew, xp, src_arr).astype(np.int16)
            else:
                arr = np.frombuffer(pcm[: (len(pcm) // 2) * 2], dtype=np.int16)
            if arr.size == 0:
                continue
            raw_concat.extend(arr.tobytes())
            if start_offset_ms is None:
                start_offset_ms = round(ts - t_first_ms, 2)
            # Sub-chunk exact offset relative to t_first_ms
            off = int(round(((ts - t_first_ms) / 1000.0) * rx_sr))
            src_start = 0
            if off < 0:
                src_start = -off
                off = 0
            if src_start >= arr.size:
                continue
            # Avoid minor jitter overlap (> 15ms gap inserts real silence; tiny jitter appends smoothly)
            if off < cursor and (cursor - off) < int(0.15 * rx_sr):
                off = cursor
            if off >= total_samples:
                continue
            take = min(arr.size - src_start, total_samples - off)
            if take > 0:
                out[off : off + take] = arr[src_start : src_start + take]
                cursor = max(cursor, off + take)

        active_dur_s = len(raw_concat) / float(rx_sr * 2) if raw_concat else 0.0
        return out.tobytes(), rx_sr, active_dur_s, start_offset_ms

    def finalize_mp4(
        self,
        out_mp4: Path,
        trim_start_ms: float | None = None,
        trim_end_ms: float | None = None,
        avatar_rx_wav_out: Path | None = None,
        mux_driving_wav: Path | None = None,
    ) -> dict[str, Any]:
        """Encode recorded video + audio into wall-clock-synced H.264/AAC MP4 via streaming pipe.

        If `mux_driving_wav` is given (for T4 listening_5x126s & T3 listening clips):
          1. Saves raw avatar RX audio to `avatar_rx_wav_out` (for spurious-speaking / echo check)
          2. Muxes `mux_driving_wav` (aligned to t=0 of trimmed video) into `out_mp4`
        """
        from PIL import Image

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg binary is required on PATH")

        recs = [
            rec
            for rec in self._frame_records
            if (trim_start_ms is None or rec[0] >= trim_start_ms)
            and (trim_end_ms is None or rec[0] <= trim_end_ms)
        ]
        if not recs:
            raise RuntimeError("No video frames captured inside recording window")

        # Use max resolution observed in window (handles WebRTC bitrate ramp-up, e.g. 640x356 -> 1280x714!)
        max_h = max(r[2] for r in recs)
        max_w = max(r[3] for r in recs)
        ew, eh = max_w - (max_w % 2), max_h - (max_h % 2)
        t_first = recs[0][0]
        t_last = recs[-1][0]
        span_s = max(1.0 / self.target_fps, (t_last - t_first) / 1000.0) if len(recs) >= 2 else (1.0 / self.target_fps)
        out_fps = float(self.target_fps)
        n_cfr = max(1, int(round(span_s * out_fps)) + 1)
        video_dur_s = n_cfr / out_fps

        # Build wall-clock-aligned RX audio track (preserves silence gaps & sync!)
        rx_pcm, rx_sr, active_rx_dur_s, rx_start_offset_ms = self._build_timeline_rx_pcm(t_first, video_dur_s)
        avatar_rx_dbfs = pcm_rms_dbfs(rx_pcm) if active_rx_dur_s > 0 else -120.0

        if avatar_rx_wav_out is not None:
            write_pcm16_wav(avatar_rx_wav_out, rx_pcm if rx_pcm else b"\x00\x00" * rx_sr, rx_sr)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            if mux_driving_wav is not None:
                audio_in = mux_driving_wav
                audio_dur_s = resample_wav_to_pcm16(mux_driving_wav, 16000)[1]
                use_shortest = True
            else:
                audio_in = td_p / "rx.wav"
                write_pcm16_wav(audio_in, rx_pcm if rx_pcm else b"\x00\x00" * rx_sr, rx_sr)
                audio_dur_s = active_rx_dur_s if active_rx_dur_s > 0 else video_dur_s
                use_shortest = False

            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{ew}x{eh}", "-pix_fmt", "rgb24", "-r", f"{out_fps:.4f}",
                "-i", "pipe:0",
                "-i", str(audio_in),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
            ]
            if use_shortest:
                cmd.append("-shortest")
            cmd.append(str(out_mp4))
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                idx = 0
                last_path: Path | None = None
                cached_bytes: bytes = b""
                step_ms = 1000.0 / out_fps
                for k in range(n_cfr):
                    t_grid = t_first + k * step_ms
                    while idx + 1 < len(recs) and recs[idx + 1][0] <= t_grid:
                        idx += 1
                    fp = recs[idx][1]
                    if fp != last_path:
                        with Image.open(fp) as im:
                            im_rgb = im.convert("RGB")
                            if im_rgb.size != (ew, eh):
                                im_rgb = im_rgb.resize((ew, eh), Image.BILINEAR)
                            cached_bytes = im_rgb.tobytes()
                        last_path = fp
                    try:
                        proc.stdin.write(cached_bytes)
                    except BrokenPipeError:
                        break
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg encode failed (rc={rc}): {stderr_out[:400]}")

        pts_in_win = [
            ts for ts in self.unique_pts_ms
            if (trim_start_ms is None or ts >= trim_start_ms)
            and (trim_end_ms is None or ts <= trim_end_ms)
        ]
        eff_fps = round((len(recs) - 1) / span_s, 3) if len(recs) >= 2 else out_fps
        av_drift_ms = round(abs(video_dur_s - audio_dur_s) * 1000.0, 2) if audio_dur_s > 0 else None
        return {
            "out_mp4": str(out_mp4),
            "width": ew,
            "height": eh,
            "n_frames_total": len(recs),
            "n_unique_frames": len(pts_in_win),
            "eff_fps": eff_fps,
            "video_dur_s": round(video_dur_s, 3),
            "audio_dur_s": round(audio_dur_s, 3),
            "av_drift_ms": av_drift_ms,
            "rx_start_offset_ms": rx_start_offset_ms,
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


def get_wav_duration_s(wav_path: Path, fallback_s: float = 25.0) -> float:
    """Return exact duration in seconds from a local WAV header, or fallback_s if absent."""
    try:
        if wav_path.is_file():
            with wave.open(str(wav_path), "rb") as w:
                sr = w.getframerate()
                if sr > 0:
                    return w.getnframes() / float(sr)
    except Exception:
        pass
    return fallback_s


def load_f2f_durations(kit_dir: Path, case_ids: list[str]) -> list[tuple[str, float]]:
    """Return (case_id, exact_duration_s) using local WAVs or f2f_100_case_manifest.json (never a fixed 22s guess)."""
    manifest_durs: dict[str, float] = {}
    mp = kit_dir / "manifests/f2f_100_case_manifest.json"
    if mp.is_file():
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
            rows = raw.get("cases", raw) if isinstance(raw, dict) else raw
            for r in rows:
                cid = r.get("case_id")
                d = r.get("duration_s") or r.get("audio_duration_s")
                if cid and d:
                    manifest_durs[str(cid)] = float(d)
        except Exception:
            pass
    out: list[tuple[str, float]] = []
    for cid in case_ids:
        wp = kit_dir / f"stimuli/f2f_100_wav_16k/{cid}.wav"
        dur = get_wav_duration_s(wp, fallback_s=manifest_durs.get(cid, 28.0))
        out.append((cid, dur))
    return out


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

    Hardened against false positives:
      1. Requires assistant RX audio to be actively speaking near `t_interrupt_start_ms`
         (within `[t_interrupt_start_ms - 500ms, t_interrupt_start_ms + 120ms]`); otherwise
         marks `valid_trial=False, graceful=False` (never reports fake `stop_lat_ms=0`!).
      2. Scans 20ms RX windows after `t_interrupt_start_ms`: finds first continuous silence span
         (`>= silence_hold_ms` below `speech_thresh_dbfs`) -> `t_assistant_stop_ms`.
      3. If `t_stop is None` (assistant ignored barge-in), sets `resp_lat_s = None` (never falsely
         treats ongoing old speech at `t_interrupt_end_ms` as a `0.000s` new reply!).
      4. Counts `echo_self_trigger_count`: spurious assistant speech bursts (`>= 2` windows) occurring
         during `[t_stop + 200ms, t_interrupt_end_ms - 100ms]` while the user is still interrupting.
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

    # 0. Verify assistant was actually speaking at/around interruption start
    speaking_near_int = any(
        (t_interrupt_start_ms - 500.0) <= w_ts <= (t_interrupt_start_ms + 120.0) and db > speech_thresh_dbfs
        for w_ts, db in windows
    )
    if not speaking_near_int:
        return {
            "t_assistant_stop_ms": None,
            "t_next_reply_first_audio_ms": None,
            "stop_lat_ms": None,
            "resp_lat_s": None,
            "graceful": False,
            "echo_self_trigger_count": 0,
            "valid_trial": False,
        }

    # 1. Detect stop of old assistant speech after t_interrupt_start_ms
    t_stop: float | None = None
    sil_start: float | None = None
    for w_ts, db in windows:
        if w_ts < t_interrupt_start_ms:
            continue
        if db <= speech_thresh_dbfs:
            if sil_start is None:
                sil_start = w_ts
            if (w_ts + 20.0 - sil_start) >= silence_hold_ms:
                t_stop = sil_start
                break
        else:
            sil_start = None

    # 2. Detect echo self-trigger bursts during user interruption after assistant stopped
    echo_cnt = 0
    if t_stop is not None:
        in_burst = False
        burst_consec = 0
        for w_ts, db in windows:
            if w_ts < (t_stop + silence_hold_ms) or w_ts > (t_interrupt_end_ms - 100.0):
                continue
            if db > speech_thresh_dbfs:
                burst_consec += 1
                if burst_consec >= 2 and not in_burst:
                    echo_cnt += 1
                    in_burst = True
            else:
                burst_consec = 0
                in_burst = False

    # 3. Detect onset of new reply ONLY if old speech actually stopped
    t_next: float | None = None
    if t_stop is not None:
        search_after = max(t_interrupt_end_ms, t_stop + silence_hold_ms)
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
        "echo_self_trigger_count": echo_cnt,
        "valid_trial": True,
    }


def wait_for_rx_reply_end_sync(
    recorder: MediaStreamRecorder,
    t_after_ms: float,
    max_wait_s: float = 20.0,
    silence_tail_s: float = 1.6,
    speech_thresh_dbfs: float = -40.0,
) -> None:
    """Block until assistant finishes speaking (onset followed by `silence_tail_s` quiet) or `max_wait_s`."""
    t0 = time.monotonic()
    heard_speech = False
    last_speech_wall = t0
    while (time.monotonic() - t0) < max_wait_s:
        recent = [c for c in recorder.audio_chunks if c[0] >= t_after_ms]
        for ts, pcm, _ in recent[-6:]:
            if pcm_rms_dbfs(pcm) > speech_thresh_dbfs:
                heard_speech = True
                last_speech_wall = time.monotonic()
        if heard_speech and (time.monotonic() - last_speech_wall) >= silence_tail_s:
            return
        if not heard_speech and (time.monotonic() - t0) >= min(12.0, max_wait_s):
            return
        time.sleep(0.15)


async def wait_for_rx_reply_end_async(
    recorder: MediaStreamRecorder,
    t_after_ms: float,
    max_wait_s: float = 20.0,
    silence_tail_s: float = 1.6,
    speech_thresh_dbfs: float = -40.0,
) -> None:
    """Async wait until assistant finishes speaking (onset followed by `silence_tail_s` quiet) or `max_wait_s`."""
    import asyncio

    t0 = time.monotonic()
    heard_speech = False
    last_speech_wall = t0
    while (time.monotonic() - t0) < max_wait_s:
        recent = [c for c in recorder.audio_chunks if c[0] >= t_after_ms]
        for ts, pcm, _ in recent[-6:]:
            if pcm_rms_dbfs(pcm) > speech_thresh_dbfs:
                heard_speech = True
                last_speech_wall = time.monotonic()
        if heard_speech and (time.monotonic() - last_speech_wall) >= silence_tail_s:
            return
        if not heard_speech and (time.monotonic() - t0) >= min(12.0, max_wait_s):
            return
        await asyncio.sleep(0.15)


def slice_first_n_seconds_wav(src_wav: Path, out_wav: Path, seconds: float = 3.0) -> Path:
    """Extract exact first `seconds` of src_wav at 16 kHz mono s16le (used for 3.0s barge-in clip)."""
    pcm, _ = resample_wav_to_pcm16(src_wav, 16000)
    n_bytes = int(round(16000 * seconds)) * 2
    write_pcm16_wav(out_wav, pcm[:n_bytes], 16000)
    return out_wav


def append_e2e_log_dedup(log_path: Path, row: dict[str, Any]) -> None:
    """Idempotently upsert one e2e_conv turn row by case_id (prevents duplicates on retry/sharding)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    if log_path.is_file():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                k = str(d.get("case_id") or "")
                if k:
                    if k not in rows_by_id:
                        order.append(k)
                    rows_by_id[k] = d
            except Exception:
                continue
    cid = str(row.get("case_id") or "")
    if cid and cid not in rows_by_id:
        order.append(cid)
    if cid:
        rows_by_id[cid] = row
    log_path.write_text(
        "\n".join(json.dumps(rows_by_id[k], ensure_ascii=False) for k in order) + "\n",
        encoding="utf-8",
    )


def merge_bargein_report(out_path: Path, new_trials: list[TurnTelemetry]) -> dict[str, Any]:
    """Merge new Barge-In trials into any existing barge_in_report.json so resumed runs never lose prior trials."""
    by_cid: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            for r in old.get("trials") or []:
                if isinstance(r, dict) and r.get("case_id"):
                    by_cid[str(r["case_id"])] = r
        except Exception:
            pass
    for t in new_trials:
        r = t.summarize(include_pts=False)
        by_cid[str(r["case_id"])] = r
    rows = sorted(by_cid.values(), key=lambda x: float(x.get("bargein_delay_s") or 0.0))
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

