# 闭源商用实时数字人平台（5 家）API 调研、对接方式与真实预算测算指南（v1.1）

> 面向外部/内部协作者的实战执行手册：覆盖 **Anam.ai**、**Beyond Presence (Genesis)**、**Tavus CVI**、**HeyGen LiveAvatar**、**Nuance Labs (Nuplex)** 5 个闭源商用平台的最新 API 入口、公平对比模式选择、音频透传格式与**按冻结题库实测时长精确核对的美元预算表**（2025–2026 公开官方定价口径）。

---

## 1. 五大闭源商用平台总览与真实预算对比

> **按冻结清单实测校验的精确时长基线**（含 15% 建连热身与重试缓冲）：
> - **`F2F Core-30`**：精确音频总长 **`9.80 min`**（30 条，均值 `19.6 s`/条，区间 `8.15–38.04 s`）→ 计费约 **12 min**；
> - **`F2F 剩余 70 条`**：精确音频总长 **`23.68 min`** → 全量 `F2F-100` 音频 `33.48 min`（计费约 **38–40 min**）；
> - **`StreamEval Human-55`**：精确有效音频总长 **`9.00 min`**（`538.6 s`）→ 含多会话切换计费约 **12–15 min**；
> - **`Listening 5×126s`**（`10.5 min`）+ **`E2E-10 对话`**（`~4 min`）+ **`Barge-In 3×`**（`~2 min`）+ **`Long-180s`**（`3.0 min`）≈ **22 min**；
> - **Tier-1 视觉核心闭环**（`Core-30 + StreamEval-55 + 5×126s + E2E-10 + Barge-In + 180s`）≈ **46–52 计费分钟** *(注：拉取 `StreamEval Human-55` 素材需执行 `pull_eval_kit.sh --tier full`，仅 ~151 MB；验收时用 `verify_submission.py --tier core` 会自动一并验收 `streameval_human55/` 下已生成的 MP4)*；
> - **Full 视觉全量**（再补 `F2F` 余下 70 条）≈ **75–85 计费分钟**；
> - **⚠️ `AMC-452`（452 会话）真实体量警示**：仅用户原始音频总长就达 **`902.31 min`（15.04 小时）**！若全程开实时视频 WebRTC 跑完双向对话，总计费时长高达 **`1,500–2,000 min`**（单平台 `$270–$650+`）。因此 **AMC-452 强烈建议走纯语音大脑 API（关闭视频渲染，并在 `predictions.jsonl` 标 `"audio_brain_only": true`）**，或列为单独预算的 Tier-2 阶段！

| 平台 (`system_id`) | 架构 / 传输 | 定制单图头像 & 55 题名额处理 | 音频直驱模式（测 `f2f_100/`） | 全栈对话模式（测 `e2e_conv/` & Table 3） | 2025–2026 官方定价与计费粒度 | **Tier-1 视觉闭环（~50m）** | **Full 视觉全量（~85m，不含 AMC）** |
|---|---|---|---|---|---|---|---|
| **Anam.ai** (`anam`) | 全栈 / WebRTC (`@anam-ai/js-sdk`, LiveKit, Pipecat) | ✅ 自定义 Persona/图（若受限走单图兜底） | ✅ **Audio Passthrough** (`enable_audio_passthrough=True`, PCM s16le 16 kHz) | ✅ 原生 4 阶段对话链路 | Free `$0` (30m, 有水印)；Starter `$12/mo` (50m, 超 `$0.16/m`)；**Explorer `$49/mo` (250m, 去水印, 3 并发, 按秒计费)** | **`$49`** *(去水印必选 Explorer)* | **`$49`** *(250m 含余量)* |
| **Beyond Presence** (`beyond`) | **模块化视频 API (`*`)** / LiveKit (`livekit-plugins-bey`) | ✅ Build 档 1 自定义图（StreamEval 走单图兜底；或 Starter 多图） | ✅ **Speech-to-Video API** (`50 credits/min`) | ⚠️ 须挂载我方同款 `GPT-Live`/级联前端（并在 manifest 填 `frontend_profile`） | Free `€0` (~50 API m)；**Build `€15/mo`** (100 API m, 超 `€0.13/m`)；Starter `€50/mo` (400 API m) | **`€15` (~$16)** | **`€15–€50`** |
| **Tavus CVI** (`tavus`) | 全栈 / Daily WebRTC (`pipecat-ai[tavus]`, LiveKit) | 主口径 `Fixed` 默认 Replica（+ `ref_persona.png`）；可选 `Image-to-Replica` 标 `custom` | ✅ **Echo Mode** (`pipeline_mode="echo"` + `conversation.echo` audio) | ✅ 原生 CVI 全栈 | Free `$0` (~25m)；**Starter `$59/mo`** (100m, 3 并发, 超 `~$0.31–0.37/m`)；6s 步进、单会话最低 30s | **`$59`** *(复用长会话防 30s 低消)* | **`$59–$65`** |
| **HeyGen LiveAvatar** (`heygen`) | 全栈 + LITE / LiveKit (`@heygen/liveavatar-web-sdk`, Pipecat) | ✅ Custom Photo Avatar（受限时走单图兜底） | ✅ **LITE Mode** (`1 credit/min`, PCM s16le **24 kHz** Base64 WS) | ✅ **FULL Mode** (`2 credits/min`) | Free `10 credits`；**Essential `$99/mo`** (`1,100 credits` = 1,100 LITE m / 550 FULL m, `~$0.09/m` LITE) | **`$99`** | **`$99`** *(视觉全量仅用 ~120 cr)* |
| **Nuance Labs** (`nuance`) | **原生全双工基座 (Nuplex)** / LiveKit (`@nuancelabs/js-sdk`) | ❌ 默认预设 (Emma / Nora) + `ref_persona.png` | ⚠️ 无自助外部 WAV 直驱（自然对话出片，标 `✅*`） | ✅ **核心对标**：原生全双工主动倾听、点头、自然打断 | `platform.nuancelabs.ai` 信用点预充（`$10–$1,000` 档，**按整秒计费**） | **`$20–$40`** | **`$30–$50`** |

> **五家打包跑通全部视觉三表（含 `F2F-100` + `StreamEval-55` + `5×126s` + `Barge-In` + `180s`，不含视频版 AMC-452）真实总预算**：约 **`$250–$320`**（均月付开发档，测完停续费）。

---

## 2. 逐平台精确接入要点与避坑清单

### (1) Anam.ai（最推荐首测：按秒计费 + 16 kHz PCM 原生对齐 + 无水印）
- `POST https://api.anam.ai/v1/auth/session-token`（`Authorization: Bearer $ANAM_API_KEY`）换取短时 Session Token；
- **`f2f_100/`**：设 `enable_audio_passthrough=True`，按实时节拍推送 16 kHz PCM；
- **`e2e_conv/` & Table 3**：关闭 passthrough 跑原生全栈对话；`Listening 5×126s` 务必注入统一静默倾听系统提示词（见 `THREE_TABLES_EXACT_BENCHMARK_SPEC.md` §5.1）；
- **避坑**：**必须买 Explorer (`$49/mo`) 去除水印**，否则水印会直接污染 Face ID 与视觉评分。

### (2) Beyond Presence (`beyond` / Genesis 1080p)
- 接入 LiveKit 插件 `@livekit/agents-plugin-bey` / `livekit-plugins-bey`；
- **`f2f_100/`**：走 Speech-to-Video API（50 credits/min）直驱；
- **`e2e_conv/` & Table 3**：严格挂载我方同款 `GPT-Live` / 级联前端并在 `run_manifest.json` 填写 `"frontend_profile": "native_s2s"` 或 `"cascaded"`；
- **避坑**：每次录完立刻显式销毁 LiveKit Room，避免 5 分钟空闲超时空烧信用点。

### (3) Tavus CVI（Phoenix 系列）
- **`f2f_100/`（Echo Mode）**：先 `POST https://tavusapi.com/v2/pals`（`{"pipeline_mode": "echo"}`），再 `POST /v2/conversations`，经 Daily `sendAppMessage` 发 `event_type: "conversation.echo"`（`modality: "audio"`）；
- **省钱必看**：Tavus 单次会话有 **30 秒最低消费**！跑 `F2F Core-30` / `Full-100` 与 `StreamEval` 短音频时，**务必复用同一条长连接会话顺序注入多条音频（中间留 2 秒静默切片点）**，不要每条新建会话，可立省 **50%–60% 分钟数**！

### (4) HeyGen LiveAvatar（原 Interactive Avatar 正式版）
- 接口 `https://api.liveavatar.com`（`X-API-KEY`）：`POST /v1/sessions/token` → `POST /v1/sessions/start`；
- **`f2f_100/`**：`"mode": "LITE"`, `"video_settings": {"quality": "high", "encoding": "H264"}`，**严格无损升频至 24 kHz s16le mono**（`ffmpeg -i in.wav -ar 24000 -ac 1 -f s16le`）按 ~1s/包推 WebSocket；
- **`e2e_conv/` & Table 3**：切换 `"mode": "FULL"` 采集原生对话、倾听与打断。

### (5) Nuance Labs（Nuplex 全双工引擎：Emma / Nora）
- 注册 `platform.nuancelabs.ai` 充值信用点，通过 `@nuancelabs/js-sdk` 接 LiveKit 录制；
- **语言与口径说明**：若账号仅支持英文，请在 `run_manifest.json` 设 `"language_mode": "en_only_platform"`，使用冻结 `stimuli/audio/en_15s_16k.wav`（前 3.000s）跑打断、标准英文 10 问跑 `e2e_conv/`，首帧正脸保存 `ref_persona.png`，`Render TTFF` 标 `N/A`（仅报真实全双工 `E2E Resp.`）。

---

## 3. 推荐实测顺序与一键验收命令

1. **Anam Explorer (`$49`)** → 跑通全流程模板；
2. **Beyond Presence (`€15–€50`)** → 挂我方前端验模块化对齐；
3. **Tavus CVI (`$59`) & HeyGen LiveAvatar (`$99`)** → 注意 Tavus 复用长会话、HeyGen LITE 升频 24 kHz；
4. **Nuance Labs (`$20–$40`)** → 重点拿满 Table 2 E2E 与 Table 3 全双工倾听/打断硬指标。

每完成一家平台立即执行严格质检并打包回传（将 `.tar.gz` 发回评测组统一出分）：
```bash
python3 scripts/verify_submission.py \
  --submission-dir ./submissions/<system_id> \
  --kit-dir ./eval_ws \
  --eval-scope closed_full \
  --tier core

bash scripts/pack_submission.sh ./submissions/<system_id> ./eval_ws closed_full core
```
