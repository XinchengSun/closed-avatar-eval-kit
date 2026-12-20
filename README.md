# Closed-Source Commercial Avatar Fair Evaluation Kit (v1.0)

> **Public, zero-login benchmark kit** for apples-to-apples evaluation of closed-source commercial real-time conversational avatar platforms (**Nuance Labs**, **Tavus CVI**, **Beyond Presence**, **Anam**, **HeyGen Interactive**) against our single-GPU real-time full-duplex system (`1×RTX 4090 ≤12 GB`) and open-source baselines.

---

## 1. One-Line Pull (Works Anywhere — Zero Login Required)

### Tier-1 Core Pack (Recommended First Run — ~19 MB)
Includes all scripts, frozen manifests, `portrait_main.png`, 5 listening faces (`p1–p5`), reference voice, `F2F Core-30`, `126s` active-listening speech, and `180s` long-horizon speech:

```bash
curl -fsSL https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/scripts/pull_eval_kit.sh | bash -s -- --tier core --dest ./closed_eval_workspace
```

### Tier-2 Full Pack (~151 MB)
Adds full `F2F-100` (all 100 WAVs) + frozen `StreamEval Human-55` (55 photorealistic human cases, 239 portrait & audio assets):

```bash
curl -fsSL https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/scripts/pull_eval_kit.sh | bash -s -- --tier full --dest ./closed_eval_workspace
```

---

## 2. Direct Release v1.0 Downloads (Zero Login)

| Bundle | Contents | Download |
|---|---|---|
| **Scripts + All Frozen Manifests** (~876 KB) | 5 scripts, `README.md`, `FAIR_EVAL_PROTOCOL.md`, F2F-100 / Core-30, StreamEval Human-55, AMC-452 manifests + `SHA256SUMS.txt` | [closed_eval_scripts_and_manifests.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/closed_eval_scripts_and_manifests.tar.gz) |
| **Tier-1 Core Stimuli Pack** (~18.3 MB) | `portrait_main.png`, `five_faces/p1..p5.png`, `ref_voice_zh_5s_16k.wav`, `F2F Core-30`, `listen_user_126s_16k.wav`, `long_180s_zh_16k.wav` | [stimuli_core_pack.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_core_pack.tar.gz) |
| **F2F-100 Full Audio Pack** (~48.7 MB) | All 100 frozen 16 kHz PCM WAVs (`F2F001.wav` – `F2F100.wav`) | [stimuli_f2f_full100.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_f2f_full100.tar.gz) |
| **StreamEval Human-55 Pack** (~82.9 MB) | Exact 55 frozen photorealistic human cases (25 speaking + 30 listening, zero anime/animals; 239 files) | [stimuli_streameval_human55.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_streameval_human55.tar.gz) |

> **AMC-452 (Audio MultiChallenge, 452 sessions)**: Pull raw audio directly from official HuggingFace dataset [`ScaleAI/audiomc`](https://huggingface.co/datasets/ScaleAI/audiomc) aligned with `manifests/amc_452_manifest.jsonl` (strictly raw audio input — no oracle transcripts).

---

## 3. Reference 5-Component Full-Duplex Stack (`GPT-Live` Optimized Infra) & Modular API Parity

Our single-GPU real-time full-duplex reference system (`Openva-Dialogue-GPT-Live` optimized infra) combines **5 tightly integrated components (4 core + 1 optional streaming voice cloner)**:

| # | Component | Exact Module (`GPT-Live` Optimized Infra) | Role & Verified Spec |
|---|---|---|---|
| **1** | **Full-Duplex Speech Brain** | **Native S2S Profile**: `GPT-Live` (or `QwenAudio / qwen3-omni-flash`)<br>**Cascaded Profile**: `Paraformer ASR + qwen3.6-flash LLM + VoxCPM2 TTS` | Bidirectional streaming audio dialogue over async WebSocket (replaces serial ASR→LLM→TTS wait in Native S2S mode) |
| **2** | **Full-Duplex FSM & Gating (Infra Core)** | `pipecat_dystream/gpt_live/`: `Silero VAD` + `OutputSpeechGate` + 4-state FSM (`listen / respond_start / respond_continue / bargein_drain`) + `RealizationBlockPacer` + mic soft-limiter | Turn-taking control, sub-second graceful barge-in (0 echo self-trigger, zero leaked tail), hot first-packet preemption |
| **3** | **Zero-Shot Streaming Voice Cloning (Optional)** | `MeanVC 2` (`voice_cloner.py`, placed between `OutputSpeechGate` and `RealizationBlockPacer`; handled natively by `VoxCPM2` in cascaded mode) | `120 ms` / 2-step real-time voice conversion with `O(1)` cache reset on barge-in |
| **4** | **Role-Gated Dyadic Motion Backbone** | `DyStream` + `RGLA` (`step_001500.pt`, rank-8 adapter on `audio_other_proj`, 12,288 params) | Frame-causal streaming motion; speaking bypassed bit-identically, active listening reacts naturally to live user audio |
| **5** | **HD Neural Renderer & Lock-Step Streaming** | `HD-LIA` (`step_120200.pt`) + static CUDA Graph replay & sliding-window cache + `SmallWebRTC UDP` (`AVSyncTimeline` 160 ms alignment + `h264_nvenc`) | Steady 25 FPS real-time full-stack on single consumer `1×RTX 4090 ≤12 GB`, zero online SR overhead |

### How to Pair Closed-Source Platforms Fairly
- **Full-Stack Commercial Platforms** (`Nuance Labs`, `Tavus CVI`, `Anam`, `HeyGen Interactive`): Test their native end-to-end stack directly against our 5-component stack.
- **Modular Speech-to-Video APIs** (`Beyond Presence (Genesis)`, marked `⋆`): Because the platform provides video rendering only (no Components #1–#3), **you MUST attach the exact same frontend speech & duplex-FSM stack** (`GPT-Live / Qwen-Omni-Realtime [+ MeanVC 2] + Silero VAD/4-state FSM`, or `Paraformer + qwen3.6-flash + VoxCPM2`) and declare `"frontend_profile": "native_s2s"` or `"cascaded"` in `run_manifest.json`.

---

## 4. Target Closed-Source Commercial Systems

| `system_id` | Commercial Platform | Avatar Mode | Pipeline Type | Fair Configuration Rule |
|---|---|---:|---|---|
| `nuance` | **Nuance Labs (Nora / Emma)** | `Fixed` | Full-stack (`S`) | Official default persona; save clear frontal frame as `ref_persona.png` |
| `tavus` | **Tavus CVI** | `Fixed` | Full-stack (`S`) | Official default CVI persona; save clear frontal frame as `ref_persona.png` |
| `beyond` | **Beyond Presence (Genesis)** | `Custom` | Modular video API (`*`) | Upload `portrait_main.png` / `p1..p5.png`; attach identical frontend Components #1–#3 above |
| `anam` | **Anam (Cara-4.1)** | `Custom` | Full-stack (`S`) | Upload `portrait_main.png` / `p1..p5.png` (declare `fixed` in `run_manifest.json` if tier-restricted) |
| `heygen` | **HeyGen Interactive** | `Custom` | Full-stack (`S`) | Upload `portrait_main.png` / `p1..p5.png`; disable non-default beauty/blur filters |

---

## 5. Exact Three-Table Metric Matrix

- **Table 1 (Quality, Lip-Sync, Dual-Modal ID, StreamEval, Blind Perceptual)**:
  - `Sync-C ↑`, `Sync-D ↓`, `Face ID ↑` on **F2F-100** (scored after **Unified DyStream 1.6× Head-ROI `512×512`** zero-stretch crop — never pre-crop manually!)
  - `Voice ID ↑`, `WER (%) ↓` (**strictly excluding mid-utterance user-interrupted turns**)
  - `StreamEval (Quality / Stability / A–V Sync)` strictly on frozen **Human-55** subset
  - `Blind Perceptual (Clarity / Nat., 1–10)` via double-blind 5x Gemini Ultra judge on `F2F001 / F2F004 / F2F007`
- **Table 2 (Latency, Throughput, Cost)**:
  - Warm `Render TTFF (s) ↓`, `Chunk (s) ↓`, `E2E Resp. (s) ↓` (TTFA from utterance end + first media boundary), `Deliv. FPS ↑` (steady-state WebRTC decoded FPS); `Model FPS` & `Peak VRAM` marked `N/A` for undisclosed cloud servers
- **Table 3 (Full-Duplex Active Listening, Barge-In, Dialogue, 180s Stability)**:
  - `Active Listening (5×126s)`: `VLM Nat. (1–5)` on 100% active windows `[10–24, 23–37, 102–116s]` + Double-Blind `Blind Nat. / Blind Stab. (1–10)` on 26s continuous active speech `[10–30s] + [104–110s]`
  - `Barge-In (1s / 2s / 5s)`: `Stop Lat. (ms) ↓`, `Resp. Lat. (s) ↓`, `Succ. (%) / Echo`
  - `AMC-452 (Audio)`: `ARS / Micro-Rubric (%)` with strictly raw audio input
  - `Long-Horizon (180s)`: `ΔFace ID (first 30s vs last 30s)`, `A/V Drift (ms)`, `Stalls (>200ms)`

Full Chinese/English rulebook: [`FAIR_EVAL_PROTOCOL.md`](FAIR_EVAL_PROTOCOL.md).

---

## 6. Key Engineering Guides & Live Demo Video

| Resource | Purpose |
|---|---|
| **[`docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md`](docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md)** | Actionable API endpoints, Audio-Passthrough / Echo / LITE vs Full-Duplex parity mapping, PCM formats, and exact 2025–2026 dollar budgets for all 5 commercial platforms (**Anam**, **Beyond Presence**, **Tavus CVI**, **HeyGen LiveAvatar**, **Nuance Labs**) |
| **[`docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md`](docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md)** | Empirical 2×2 microphone leveling (`稳压`) ablation reminder, exact `WrapedWav2Vec` root-cause proof, and verified `v2.1 SlowSpeechLinearLeveler` benchmark (-20% to -50% `high_level` RMSE vs v1) |
| **[`scripts/adaptive_mic_leveler.py`](scripts/adaptive_mic_leveler.py)** | Zero-lookahead streaming causal `SlowSpeechLinearLeveler` (`v2.1`: DC tracker + speech-aware slow linear EMA + `0.45` emergency soft guard, `<0.05 ms` CPU/hop) + acoustic diagnostic CLI |
| **[`media/gpt_live_duplex_leveling_demo.mp4`](media/gpt_live_duplex_leveling_demo.mp4)** | Live `1:24` screen recording (`OpenVA-Dialogue · GPT-Live` WebRTC UDP + MacBook Air Built-in Mic with soft-limiting: zero lip bleed even at `-9.3 dBFS` peaks) |

---

## 7. Quick Workflow

```bash
# 1. Initialize standardized submission directory
python3 scripts/capture_closed_api_template.py \
  --system tavus --avatar-mode fixed --kit-dir . --out-dir ./submissions/tavus --init-only

# 2. Capture native MP4s + millisecond telemetry JSONs (see FAIR_EVAL_PROTOCOL.md)

# 3. Run hard-gate QC validator + secret scan + pack for handback
bash scripts/pack_submission.sh ./submissions/tavus .
```
