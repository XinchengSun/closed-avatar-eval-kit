# 闭源商用实时数字人平台（5 家）API 调研、对接方式与预算测算指南

> 面向外部/内部协作者的实战执行手册：覆盖 **Tavus CVI**、**Beyond Presence (Genesis)**、**Anam.ai**、**HeyGen LiveAvatar**、**Nuance Labs (Nuplex)** 5 个闭源商用平台的最新 API 入口、公平对比模式选择、音频透传格式与精确美元预算测算（2025–2026 公开官方定价口径）。

---

## 1. 五大闭源商用平台总览与预算对比

> **时长基准估算**（含建连热身与 10% 重试缓冲）：
> - **Tier-1 核心闭环**（`F2F Core-30` ~5 min + `Listening 5×126s` ~11 min + `Barge-In 3×` ~2 min + `Long 180s` ~3.5 min + `StreamEval Human-55` ~16 min）≈ **40–45 计费分钟**；
> - **Tier-2 全量补齐**（补 `F2F` 余下 70 条 ~12 min + `AMC-452` 452 会话 ~90–120 min）≈ 额外 **105–135 计费分钟**（若先只跑视觉三表不含 AMC-452，全量视觉约 **55–60 计费分钟**）。

| 平台 (`system_id`) | 架构 / 传输 | 定制单图头像 | 音频直驱模式（测 T1 F2F / StreamEval） | 全栈对话模式（测 T2 E2E / T3 倾听&打断） | 2025–2026 官方定价与计费粒度 | **Tier-1 视觉闭环预算** | **全量视觉（含 F2F-100）预算** |
|---|---|---|---|---|---|---|---|
| **Anam.ai** (`anam`) | 全栈 / WebRTC (`@anam-ai/js-sdk`, LiveKit, Pipecat) | ✅ 支持自定义 Persona/图 | ✅ **Audio Passthrough** (`enable_audio_passthrough=True`, PCM s16le 16 kHz mono) | ✅ 原生 4 阶段对话链路 | Free `$0` (30m, 有水印)；Starter `$12/mo` (50m, 超 `$0.16/m`)；**Explorer `$49/mo` (250m, 去水印, 3 并发, 按秒计费)** | **`$49`** *(Explorer 去水印必选)* | **`$49`** *(250m 绰绰有余)* |
| **Beyond Presence** (`beyond`) | **模块化视频 API (`*`)** / LiveKit (`livekit-plugins-bey`) | ✅ Build 档起含自定义头像 | ✅ **Speech-to-Video API** (50 credits/min, 直接注入我方 TTS/WAV) | ⚠️ 须挂载我方同款 `GPT-Live`/级联前端（或 Managed Agent 100 cr/m） | Free `€0` (~50 API min, 预设脸)；**Build `€15/mo`** (100 API min, 1 自定义脸, 超 `€0.13/m`)；Starter `€50/mo` (400 API min) | **`€15` (~$16)** *(若需 5 脸自定义升级 Starter `€50`)* | **`€50` (~$55)** |
| **Tavus CVI** (`tavus`) | 全栈 / Daily WebRTC (`pipecat-ai[tavus]`, LiveKit) | ✅ Image-to-Replica (Phoenix) | ✅ **Echo Mode** (`pipeline_mode="echo"` + `conversation.echo` audio) | ✅ 原生 CVI 全栈（LLM+TTS+感知+渲染） | Free `$0` (~25m)；**Starter `$59/mo`** (100m, 3 并发, 超 `~$0.31–0.37/m`)；计费 6s 步进、单会话最低 30s | **`$59`** *(100m 覆盖 Tier-1)* | **`$59–$75`** |
| **HeyGen LiveAvatar** (`heygen`) | 全栈 + LITE / LiveKit WebRTC (`@heygen/liveavatar-web-sdk`, Pipecat) | ✅ Custom Photo Avatar | ✅ **LITE Mode** (`1 credit/min`, PCM s16le **24 kHz** mono Base64 WS) | ✅ **FULL Mode** (`2 credits/min`, HeyGen 全托管对话) | Free `10 credits`；**Essential `$99/mo`** (`1,100 credits` = 1,100 LITE min / 550 FULL min, `~$0.09/m` LITE) | **`$99`** | **`$99`** *(含 AMC-452 也够)* |
| **Nuance Labs** (`nuance`) | **原生全双工音视频基座 (Nuplex)** / LiveKit (`@nuancelabs/js-sdk`) | ❌ 默认预设 (Emma / Nora) | ⚠️ 无自助外部音频直驱（仅原生对话，F2F 固定语音需标注或限 E2E 对话评估） | ✅ **核心对标对象**：原生全双工主动倾听、点头、自然打断 | 无公开固定月费表；`platform.nuancelabs.ai` 充值信用点（`$10–$1,000` 档，**按整秒计费**） | **`$20–$40`** *(按秒充值实测)* | **`$30–$60`** |

> **五家打包跑通全部核心视觉三表（Tier-1 + F2F-100）总预算估算**：约 **`$260–$340`**（均使用月付 Developer 档，跑完即取消自动续费）。

---

## 2. 逐平台精确 API 接入要点（直接映射到 `capture_closed_api_template.py`）

### (1) Anam.ai（最推荐首测：按秒计费 + 16 kHz PCM 直驱 + 无水印）
- **认证流程**：
  1. 服务端 `POST https://api.anam.ai/v1/auth/session-token`（Header `Authorization: Bearer $ANAM_API_KEY`）生成短时 Session Token；
  2. **测 Table 1 (F2F / StreamEval)**：开启 `PersonaConfig(enable_audio_passthrough=True)`，按实时节拍推送冻结的 `16 kHz / mono / s16le` 原始 PCM，录制 WebRTC 返回的同步音视频流；
  3. **测 Table 2 & 3 (E2E / Listening / Barge-In / 180s)**：关闭 passthrough 使用 Anam 原生对话链路，直接喂入 `listen_user_126s_16k.wav` / 打断语音。
- **官方生态**：`pipecat-anam` (`AnamVideoService`)、`livekit-plugins-anam`、`@anam-ai/js-sdk`。
- **避坑**：**务必开通 Explorer (`$49/mo`) 去除水印**，否则水印会直接污染 Face ID、SyncNet 与 VLM/Gemini 视觉质量分。

### (2) Beyond Presence (`bey` / Genesis 1080p)
- **定位**：表中标 `⋆` 的**模块化纯视频渲染 API**（只负责把音频变成 1080p 人脸视频流，不含对话大脑）。
- **接入方式**：使用官方 LiveKit 插件 `@livekit/agents-plugin-bey`（Node）或 `livekit-plugins-bey`（Python），Avatar Worker 作为独立参与者进入 LiveKit 房间：
  - **测 Table 1 (F2F / StreamEval)**：使用 **Speech-to-Video API**（`50 credits/min`），直接将冻结测试音频送入 Avatar Worker 录制回传；
  - **测 Table 2 & 3 (E2E / Barge-In / AMC-452)**：严格按 [`FAIR_EVAL_PROTOCOL.md`](../FAIR_EVAL_PROTOCOL.md) 第 4 节**挂载与我方完全一致的 `GPT-Live` / `Qwen-Omni-Realtime`（或级联）前端组件**，并在 `run_manifest.json` 填写 `frontend_profile`。
- **避坑**：空闲会话在约 5 分钟静默超时前仍持续按秒计费，每条录制结束务必立刻显式关闭 LiveKit Room。

### (3) Tavus CVI（Phoenix 系列）
- **核心两步（Echo Mode 测 Table 1 固定音画同步）**：
  1. 创建 Echo PAL：`POST https://tavusapi.com/v2/pals`（Header `x-api-key: $TAVUS_API_KEY`），body 设 `{"pal_name": "EvalEcho", "pipeline_mode": "echo"}`；
  2. 创建会话：`POST https://tavusapi.com/v2/conversations` 传入 `pal_id` + `replica_id`（可用 Image-to-Replica 或官方默认 Replica），通过 Daily WebRTC `sendAppMessage` 发出 `event_type: "conversation.echo"`（`modality: "audio"`, Base64 PCM）录制；
  3. **测 Table 2 & 3 (Listening / Barge-In / E2E)**：切换回标准全栈 CVI PAL（开启内置感知、LLM、TTS 与打断）进行端到端采集。
- **避坑**：Tavus 单次会话有 **30 秒最低计费**！跑 `F2F Core-30`（每条约 8–12s）时，**强烈建议在同一个长连接会话内连续顺序注入多条音频（中间留 2 秒静默切片标记）**，不要每条新建一个会话，可立省 **60% 以上分钟数**！

### (4) HeyGen LiveAvatar（原 Interactive Avatar 正式升级版）
- **接口路径**（`https://api.liveavatar.com`，Header `X-API-KEY`）：
  1. `POST /v1/sessions/token`：
     - **测 Table 1**：传 `{"mode": "LITE", "avatar_id": "<custom_photo_id>", "video_settings": {"quality": "high", "encoding": "H264"}}`（`1 credit/min`）；
     - **测 Table 2 & 3**：传 `"mode": "FULL"`（`2 credits/min`）；
  2. `POST /v1/sessions/start` 获取 LiveKit WebRTC `ws_url` 与 token；
  3. **音频格式红线**：LITE 模式 WebSocket 推流严格要求 **PCM s16le, 24 kHz, Mono**（Base64，每包 ~1s 且 `< 1 MB`）——用 `ffmpeg -i in.wav -ar 24000 -ac 1 -f s16le` 无损重采样，严禁变速。
- **官方生态**：`pipecat-ai[heygen]`、LiveKit Agents、`@heygen/liveavatar-web-sdk`（`>=0.0.23`）。

### (5) Nuance Labs（Nuplex 全双工引擎：Emma / Nora）
- **定位**：目前最接近真正「原生音视频联合全双工」的商业对标系统，重点争夺 **Table 3（主动倾听 `5×126s` + 实时打断 `1s/2s/5s` + 180s 长时稳态）与 Table 2 E2E 延迟**！
- **接入方式**：注册 `platform.nuancelabs.ai`，充值小额 credit（按整秒计费），通过 `@nuancelabs/js-sdk` 接入底层 LiveKit WebRTC 房间录制原生视频流与帧时间戳；首帧清晰正脸保存为 `ref_persona.png` 供 ArcFace Face ID 计算。
- **公平标注**：由于自助版暂不开放自定义单图 + 外部原始 WAV 直驱，在 `run_manifest.json` 标明 `avatar_mode: "fixed"`，Table 1 的 `Sync-C / Sync-D / Face ID / Voice ID / WER` 从其真实对话响应片段提取，并在表中标注自然对话口径说明。

---

## 3. 推荐实测执行顺序（最小风险、最高性价比）

1. **第 1 站：Anam.ai Explorer (`$49`)** — 接口最干净、按秒计费、16 kHz PCM 原生对齐、无水印，最适合先跑通整套 `capture -> verify_submission.py -> pack_submission.sh` 闭环；
2. **第 2 站：Beyond Presence (`€15–€50`)** — 复用我方 `GPT-Live` 前端 + LiveKit 插件，1080p 渲染质量高且最便宜；
3. **第 3 站：Tavus CVI (`$59`) & HeyGen LiveAvatar (`$99`)** — 两大行业标杆，注意 Tavus 复用长会话省 30s 最低消费、HeyGen LITE 升频 24 kHz；
4. **第 4 站：Nuance Labs (`$20–$40`)** — 重点拿满 Table 2 E2E 与 Table 3 全双工倾听/打断硬指标。

每完成一家平台，立即运行：
```bash
python3 scripts/verify_submission.py --submission ./submissions/<system_id> --kit-dir .
bash scripts/pack_submission.sh ./submissions/<system_id> .
```
回传 `.tar.gz` 给评测组后，统一经由 `score_closed_submission.py`（统一 `1.6×` DyStream 头部 ROI 裁切 + SyncNet + ArcFace + 5x Gemini 双盲裁判）出分入表。
