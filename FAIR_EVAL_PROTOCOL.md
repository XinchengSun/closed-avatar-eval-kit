# 实时对话数字人公平评测规范与 5 组件参照架构（Fair Eval Protocol v1.1）

> **目标**：让所有协作成员在**完全统一、不可篡改的冻结题库与公平口径**下，对 **5 家闭源商用平台**及 **3 个重型开源模型（100% 无损复现）**完成采集、质检与回传。
> **逐列精确公式、可测性矩阵、边界兜底规则与硬门控参数**请以主规范 [`docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md`](docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md) 为准。

---

## 一、评测对象（5 个闭源商用系统）

| 系统标识 (`system_id`) | 商业平台 | 形象定制 (`Avatar`) | 架构类型 | 公平对比要求 |
|---|---|---:|---|---|
| `nuance` | **Nuance Labs (Nora / Emma)** | `Fixed` | 全栈闭源 (`S`) | 使用官方默认预设形象（Nora 或 Emma），采集首帧清晰正脸保存为 `ref_persona.png` 供 Face ID 对齐 |
| `tavus` | **Tavus CVI** | `Fixed` | 全栈闭源 (`S`) | 使用官方默认 CVI 形象，保存首帧正脸 `ref_persona.png` |
| `beyond` | **Beyond Presence (Genesis)** | `Custom` | 模块化视频 API (`*`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`；ASR–LLM–TTS 端到端链路严格对齐我方同栈（`qwen3-omni-flash` 或统一 TTS 输入） |
| `anam` | **Anam (Cara-4.1)** | `Custom` | 全栈闭源 (`S`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`（若账号仅限预设形象须在 `run_manifest.json` 如实标注 `avatar_mode="fixed"`） |
| `heygen` | **HeyGen LiveAvatar** | `Custom` | 全栈闭源 (`S`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`，关闭非默认美颜/降噪滤镜（LITE 24 kHz 测口型，FULL 测全栈对话） |

---

## 二、三张总表逐列评测定义（每列考什么、怎么算）

### Table 1：说话质量、口型同步、双模态身份、StreamEval 与双盲感知

| 列名 | 方向 | 题库 | 精确计算口径与公平红线 |
|---|:---:|---|---|
| `Sync-C` / `Sync-D` | ↑ / ↓ | `F2F-100`（必测 Core-30，推荐 100/100） | **统一 DyStream `1.6×` 头部 ROI 裁切（`512×512 @ 25fps`，严禁拉伸与黑边）** 后跑官方 LatentSync SyncNet，消除半身/720p/1080p 构图差异 |
| `Face ID` | ↑ | `F2F-100` | 同上统一头部 ROI，InsightFace `buffalo_l` ArcFace @ 2 FPS 计算生成帧与参考人像（`Custom` 用 `portrait_main.png`；`Fixed` 用 `ref_persona.png`）余弦相似度 |
| `Voice ID` | ↑ | `F2F-100` / 实时对话 | WavLM-Base-Plus-SV 计算生成语音与参考音色（或同会话首句自一致性）余弦相似度 |
| `WER (%)` | ↓ | `F2F-100` | SenseVoiceSmall / Whisper 识别生成音频并与参考文本比对；**硬规则：严格剔除用户中途打断（interrupted）的回合** |
| `StreamEval (Quality / Stability / A–V Sync)` | ↑ / ↑ / ↑ | **冻结 `StreamEval (Human-55)`** | **仅评 55 条真人写实子集（25 说话 + 30 倾听，彻底剔除动漫/动物非真人题）**，回传后由评测组用统一本地多模态裁判（OmniJEV / Qwen-VL v2 结构化 5 秒切片裁判，严格对齐 `streameval_official_anchors.json`）跨全方法统一出分 |
| `Blind Perceptual (Clarity / Nat.)` | ↑ / ↑ | `F2F001 / F2F004 / F2F007` | 回传原始 MP4 后由评测组统一匿名打乱（`Method_A..Z`），交 5x Gemini Ultra 原生视频双盲评审（1–10 分） |

### Table 2：端到端延迟、真实交付帧率与单流成本

| 列名 | 方向 | 说明与采点要求 |
|---|:---:|---|
| `Render TTFF (s)` | ↓ | 音频/指令送达渲染侧 → 收到第 1 帧解码 RGB 视频帧的耗时（不含冷启动建连）；闭源无法拆分时记首帧视频相对请求发出时间 |
| `Chunk (s)` | ↓ | 流式视频输出块粒度（按 SDK 文档或实测帧包突刺间隔记录；未知标 `N/A`） |
| `E2E Resp. (s)` | ↓ | **用户语音结束 (`t_utterance_end`) → 收到助手首包音频 (`TTFA`)**，并同时记录首帧同步音视频边界 (`first_media_boundary_s`) |
| `Model FPS` | ↑ | 闭源服务端算力不可见，统一记 `N/A`（严禁猜测） |
| `Deliv. FPS` | ↑ | WebRTC 接收端稳态 30s 以上实际解码呈现帧率（总有效解码帧数 / 有效时长，不含建连黑屏） |
| `Peak VRAM (GB)` | ↓ | 闭源云端不可见，统一记 `N/A`（在 `run_manifest.json` 记录单分钟美元费率与并发套餐即可） |

### Table 3：全双工主动倾听、实时打断、音频对话与 3 分钟长时稳定性

| 列名 | 方向 | 题库 | 精确采点与公平红线 |
|---|:---:|---|---|
| `Tier` | 分类 | — | `Dyn.`（随用户语音实时做出点头/眨眼/表情反馈）或 `Idle`（固定循环/静止） |
| `VLM Nat. (1–5)` | ↑ | `Active Listening (5×126s)` | 馈入真实用户讲话 `listen_user_126s_16k.wav`，仅评 **100% 活跃语音窗口** `[10–24s, 23–37s, 102–116s]`（448px @ 10fps） |
| `Blind Nat. / Blind Stab. (1–10)` | ↑ / ↑ | `Active Listening (5×126s)` | 回传 5 张脸完整 126s 视频，由评测组统一截取 **26s 连续活跃段 `[10–30s] + [104–110s]`** 匿名交 5 路 Gemini Ultra 双盲评审 |
| `Barge-In (Stop Lat. / Resp. Lat. / Succ. & Echo)` | ↓ / ↓ / ↑ | **3 次真实语音打断 (`1s / 2s / 5s`)** | 助手开口后分别在第 `1.0s / 2.0s / 5.0s` 注入用户真实打断语音：`Stop Lat.` = 打断注入至助手停声毫秒数；`Resp. Lat.` = 用户说完至助手新回复首音秒数；记录成功率与回声误触次数 |
| `AMC-452 (ARS / Micro %)` | ↑ | `ScaleAI/audiomc`（452 会话） | **严格仅输入原始音频 (`user_turn_*_audio`)，严禁喂文本转录**；记录助手每轮输出音频/转写供统一 Rubric 裁判 |
| `Long-Horizon (180s): ΔFace ID / A/V Drift / Stalls` | ↑ / ↓ / ↓ | `long_180s_zh_16k.wav`（180s） | 首 30s 与末 30s 的 Face ID 差值（越接近 0 或为正越稳）；音画时间偏移（ms）；帧间隔 `>200 ms` 卡顿次数 |

---

## 三、公平对比 8 条铁律（提交前必核）

1. **严禁换题或挑题**：所有输入文件必须与本工具包 `SHA256SUMS.txt` 完全一致；禁止跳过失败/难样本（失败须如实记录在 `run_manifest.json`）。
2. **统一音频驱动与采样率**：所有语音输入源为 `16 kHz / mono / 16-bit PCM WAV`（若 SDK 要求 24k/48k，须无损重采样且不得改变语速/时长）。
3. **保留原生画幅与音轨**：录制输出 MP4 时保留平台原始分辨率、帧率与原生音轨（`H.264 + AAC`），**不要自己提前裁脸**——统一头部 `1.6×` ROI 裁切由 `score_closed_submission.py` 自动对所有方法一致执行。
4. **冷热启动分离**：记录 `Table 2` 延迟前先完成 WebRTC 建连与 1 轮热身（warmup），将建连时间与稳态响应延迟分开记录。
5. **静音/全黑门控**：每条视频提交前必须跑过 `verify_submission.py`（检查音视频流完整、非黑屏、说话任务非静音、倾听任务含对齐用户音轨、时长误差合理）。
6. **分档省预算跑法**（精确时长见 `docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md`）：
   - **第一档（视觉核心闭环，~46–52 min，约 `$16–$99` / 平台）**：`F2F Core-30 (9.8m)` + `StreamEval Human-55 (9.0m)` + `Active Listening 5×126s (10.5m)` + `E2E-10 对话` + `Barge-In (1s/2s/5s)` + `Long-180s (3m)` *(注：含 `StreamEval Human-55` 素材请直接 `pull_eval_kit.sh --tier full` 拉取 ~151 MB)*；
   - **第二档（全量补齐）**：补齐 `F2F` 剩余 70 条（`+23.7m` 至 100/100）+ `AMC-452`（452 会话用户语音 `902.3m`，强烈建议仅调纯音频对话大脑 API 省视频费）。
7. **禁止泄露账号密钥**：提交目录与日志中严禁包含 API Key、Cookie 或账户密码。
8. **标准目录结构回传**：按以下目录打包并通过 `pack_submission.sh` 提交：

```text
<system_id>/
  run_manifest.json               # 平台版本、套餐、avatar_mode、采集日期、单分钟费用
  f2f_100/
    F2F001.mp4 ... F2F100.mp4     # 至少包含 core30_ids.txt 中的 30 条
    telemetry/F2F001.json ...
  streameval_human55/
    sa_v1_061_avatar_performance.mp4 ...  # 严格按 streameval_human_aligned_manifest.jsonl 55 条
  listening_5x126s/
    p1.mp4 ... p5.mp4             # 5 张脸 × 126s（含对齐用户语音）
  e2e_conv/                       # 全栈对话独立目录（专测 Voice ID / WER / E2E Resp.，不与 f2f_100 混放）
    conv_01.mp4 ... conv_10.mp4
    e2e_conv_log.jsonl
  barge_in/
    bargein_1s.mp4, bargein_2s.mp4, bargein_5s.mp4
    barge_in_report.json          # trials[] + summary: stop_lat_ms, resp_lat_s (自打断句末算起), graceful, echo_self_trigger_count
  long_180s/
    long_180s_zh.mp4
    telemetry_180s.json           # frame_pts_ms, stalls_gt_200ms, av_drift_ms
  amc_452/                        # 第二档：452 会话回复音频/文本记录
    predictions.jsonl
  ref_persona.png                 # Fixed 形象平台必填（首帧清晰正脸）
```

---

## 四、我方参照系统完整 5 组件架构（`GPT-Live` 优化版全双工 Infra）与模块化 API 对齐规范

为了确保所有评测同事清晰掌握「我方端到端系统由哪几个组件构成」以及「测模块化闭源视频 API（如 Beyond Presence）时必须带上哪些前端组件」，下表锁定我方最新 `Openva-Dialogue-GPT-Live` 优化版全双工 Infra 的完整 **5 组件闭环**（4 个核心必选 + 1 个可选实时音色克隆）：

| # | 组件名称 | 具体模块（`GPT-Live` 优化版 Infra） | 作用与关键规格 |
|---|---|---|---|
| **1** | **全双工语音大脑** | **原生 S2S 主档：`GPT-Live`**（或同级 `QwenAudio / qwen3-omni-flash`）；<br>**单卡级联兼容档**：`Paraformer ASR + qwen3.6-flash LLM + VoxCPM2 TTS` | 异步 WebSocket 双向实时音频对话，原生 S2S 一步替代传统 ASR→LLM→TTS 串行等待 |
| **2** | **全双工状态机与门控（Infra 调度核）** | **`pipecat_dystream/gpt_live/`**：`Silero VAD` + `OutputSpeechGate` + 四态 FSM（`listen / respond_start / respond_continue / bargein_drain`）+ `RealizationBlockPacer` + 麦克风软压缩稳压（`_level_user_mic_hop`） | 精准控制话轮切换、亚秒级平滑打断（0 回声误触、无残音泄漏）、首包热抢占 |
| **3** | **零样本流式音色克隆（可选）** | **`MeanVC 2`**（`voice_cloner.py`，位于 `OutputSpeechGate` 与 `RealizationBlockPacer` 之间；级联档由 `VoxCPM2` 原生完成） | `120 ms` / 2 步实时变声，支持任意参考音色克隆，打断时 `O(1)` 瞬时清缓存 |
| **4** | **角色门控双流动作主干** | **`DyStream` + `RGLA`（`step_001500.pt`）** | 因果流式动作生成；在 `audio_other_proj` 挂载 rank-8 残差低秩适配器（仅 `12,288` 参数），说话态严格旁路、倾听态随用户语音自然反馈 |
| **5** | **高清神经渲染 + 低延迟锁步推流** | **`HD-LIA`（`step_120200.pt`）+ 静态 CUDA Graph 复用 & 滑动窗口缓存 + `SmallWebRTC UDP`**（`AVSyncTimeline` 160 ms 音画对齐 + `h264_nvenc`） | 单卡 `1×RTX 4090 ≤12 GB` 稳态 25 FPS 实时并发渲染，推理 0 超分开销 |

### 闭源系统前端组件对齐规则（实测必守）
1. **全栈闭源商业系统**（`Nuance Labs`、`Tavus CVI`、`Anam`、`HeyGen LiveAvatar`）：平台已内置「语音大脑 + 打断状态机 + 视频渲染」，**直接按官方原生全栈端到端实测**，与我方完整 5 组件全栈直接公平对打。
2. **模块化纯视频闭源 API**（`Beyond Presence (Genesis)` 等，表中标 `⋆`）：平台仅提供视频渲染，不含组件 ①②③；实测端到端指标（`E2E Resp.`、`Voice ID`、`WER`、`Barge-In`、`AMC-452`）时，**必须挂载与我方完全一致的前端语音与状态机组件**（原生 S2S 档：`GPT-Live / Qwen-Omni-Realtime` + 可选 `MeanVC 2` + 同一 `Silero VAD / 四态 FSM`；或级联档：`Paraformer + qwen3.6-flash + VoxCPM2`），并在 `run_manifest.json` 的 `frontend_profile` 字段中如实注明 `"native_s2s"` 或 `"cascaded"`。

---

## 五、主动倾听音频稳压提醒 & 5 大闭源商用平台实操手册

- **麦克风稳压（Audio Leveling）提醒与实测演示**：主动倾听任务（`step_001500.pt` 及同类流式音频驱动模型）对输入音频的异常幅值/瞬态尖峰高度敏感（与音色基本无关，主要源于未归一化波形直入 `Wav2Vec2` 8s 缓存 `GroupNorm` 引起的分布偏移）。详见 [`docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md`](docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md)、升级版因果稳压脚本 [`scripts/adaptive_mic_leveler.py`](scripts/adaptive_mic_leveler.py) 及实录演示视频 [`media/gpt_live_duplex_leveling_demo.mp4`](media/gpt_live_duplex_leveling_demo.mp4)。
- **5 家闭源商用平台 API 接入与预算测算**：各平台精确 REST/WebSocket/WebRTC 入口、音频透传采样率（16 kHz / 24 kHz）、计费粒度与 Tier-1/Tier-2 美元预算表，见 [`docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md`](docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md)。
