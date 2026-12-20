# 三张主表逐列精确评测口径、可测性总矩阵与无损公平铁律（v1.1）

> **本文档是外部/协作团队部署并跑通全部基准测试的唯一权威规范**。
> 覆盖论文 **Table 1（11 列）、Table 2（10 列）、Table 3（11 列）** 的每一列定义、解压后的精确素材路径、输出命名、计算公式、可测性矩阵、边界兜底规则与硬门控验收口径。

---

## 0. 两条不可动摇的铁律（所有提交必签 `run_manifest.json`）

### 铁律 A：100% 公平对比（Apples-to-Apples）
1. **输入题库绝对冻结**：所有输入清单均通过 `manifests/SHA256SUMS.txt` 严格校验（`F2F-100` 与 `StreamEval Human-55` 每条音视频资产还内置逐文件 `sha256` 字段），严禁换题、挑题、静默跳过难样本。
2. **保留原生画幅与音轨，严禁私自裁脸**：提交 MP4 必须保留平台/模型原生分辨率、帧率与音轨（`H.264 + AAC`）。所有方法的统一 `1.6×` DyStream 头部 ROI 裁切（`512×512 @ 25fps` 无拉伸）由评测组统一执行。
3. **模块化闭源视频 API 必须对齐同一前端**：仅提供视频渲染的闭源 API（如 `Beyond Presence (Genesis)`）测端到端指标时，必须挂载与我方完全一致的语音与状态机组件（详见 `FAIR_EVAL_PROTOCOL.md` 第四节），并在 `run_manifest.json` 将 `frontend_profile` 填为 `"native_s2s"` 或 `"cascaded"`。
4. **严格口径一致**：`StreamEval` 只评冻结真人 **Human-55**（0 动漫/动物）；`WER` 严格剔除用户中途打断回合；`AMC-452` 严格仅喂原始音频，**严禁喂 `user_transcript` 文本**。
5. **失败样本如实申报**：跑崩/超时/黑屏样本必须保留日志并将 `case_id` 填入 `run_manifest.json["failed_cases"]`，严禁静默跳过。

### 铁律 B：100% 数值无损复现别人方法（Zero Silent Degradation）
评测开源基线（含 `AptAvatar 14B`、`TaoMate-R1 / MiniMax-H3`、`Vidu S3 Pro` 等重型模型）时：
- **严禁**把分辨率降到官方默认以下（如 720p/768p/1080p 降成 480p）；
- **严禁**减少官方默认去噪步数（NFE）或关闭官方默认 CFG；
- **严禁**在官方未提供低比特权重时私加有损 INT4/INT8 量化（官方已发布校准版如 `Vidu S3 Pro w4a8`、`Realita FP8` 除外，须在 `checkpoint_variant` 注明 official checkpoint）；
- **允许且推荐的 100% 无损省显存手段**：**逐层/逐块 CPU Offload（Pinned RAM ↔ GPU）**、**阶段解耦（先跑完 Text Encoder 缓存并释放显存再起 DiT/Refiner）**、**多卡/多机 TCP 流水线并行（Pipeline Parallelism）**——与原生多卡 H100 输出数学逐位等价，但 **Table 2 延迟/显存必须诚实标为 `N/A (offload/PP)` + 原生单/双卡 OOM 下界**。

---

## 1. 解压后精确素材路径树（执行 `pull_eval_kit.sh --dest ./eval_ws` 后）

```text
eval_ws/
  manifests/
    SHA256SUMS.txt                         # 6 个冻结清单严格 SHA-256
    f2f_100_case_manifest.json             # 100 条 F2F 元信息 + 逐条 wav 16k sha256
    core30_ids.txt                         # 精确 30 条 Core-30 ID（F2F001, F2F004, ..., F2F097）
    all100_core30_first_ids.txt
    streameval_human_aligned_manifest.jsonl # 55 条真人写实题（25 说话 + 30 倾听）+ 逐文件 sha256
    amc_452_manifest.jsonl                 # 452 多轮音频会话 + rubric
    streameval_official_anchors.json       # StreamEval v2 协议锚点
  stimuli/
    portraits/
      portrait_main.png                    # 主人像（F2F-100 / Long-180s）
      five_faces/p1.png ... p5.png         # 5 张主动倾听人像（Listening 5x126s）
    audio/
      ref_voice_zh_5s_16k.wav              # 5s 参考克隆音色
      listen_user_126s_16k.wav             # 126.0s 主动倾听用户连续语音（RMS -26.1 dBFS）
      long_180s_zh_16k.wav                 # 180.0s 长时连续中文语音
      zh_15s_16k.wav                       # 冻结中文通用/打断测试语音（取前 3.000s 作中文打断音）
      en_15s_16k.wav                       # 冻结英文通用/打断测试语音（取前 3.000s 作纯英文平台打断音）
    f2f_100_wav_16k/
      F2F001.wav ... F2F100.wav            # Core 包内含 Core-30 条，Full 包内含全部 100 条
    streameval_human55/                    # Full 包解压后按 case_id（点换下划线）分目录：
      sa_v1_061_avatar_performance/
        portrait.jpg                       # 该题冻结人像
        audio_01_163.wav, audio_02_164.wav # 该题冻结 24 kHz 音频段（按序号顺序拼接）
      ...（共 55 个子目录）
    amc_452_audio_pack_v1/                 # 外部运行 scripts/prepare_amc_452.py 生成（Qizhi 自动软链）
```

---

## 2. 总可测性矩阵：「能不能测」一目了然

> 图例：`✅` = 必测；`✅*` = 必测且带透明口径标注；`N/A` = 架构原生不适用；`N/A (offload)` = 走无损卸载/PP 时 Table 2 原生速度/显存不适用。

### 2.1 Table 1（11 列）

| 方法 / 系统 (`system_id`) | `Avatar` | `Sync-C/D` (F2F-100) | `Face ID` (F2F-100) | `Voice ID` (`e2e_conv/`) | `WER (%)` (`e2e_conv/`) | `StreamEval (Human-55)` 3 列 | `Blind Perceptual` (Clarity / Nat.) |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Nuance Labs (Nora/Emma)** `$^\S$` | `Fixed` | `✅*` *(对话出片)* | `✅*` *(对 `ref_persona.png`)* | `✅` | `✅` | `✅*` *(单预设形象兜底)* | `✅*` *(对话出片)* |
| **Tavus CVI** `$^\S$` | `Fixed` *(主口径；若用 Image-to-Replica 标 `custom`)* | `✅` *(Echo Mode 直驱)* | `✅*` *(对 `ref_persona.png`)* | `✅` *(全栈 `e2e_conv/`)* | `✅` *(全栈 `e2e_conv/`)* | `✅*` *(若头像名额受限走单头像兜底)* | `✅` (`F2F001/004/007`) |
| **Beyond Presence (Genesis)** `$^\star$` | `Custom` | `✅` *(Speech-to-Video)* | `✅` *(对 `portrait_main.png`)* | `✅*` *(挂统一前端)* | `✅*` *(挂统一前端)* | `✅*` *(按套餐名额，单头像兜底须注明)* | `✅` (`F2F001/004/007`) |
| **Anam (Cara-4.1)** `$^\S$` | `Custom` | `✅` *(Audio Passthrough)* | `✅` *(对 `portrait_main.png`)* | `✅` *(全栈 `e2e_conv/`)* | `✅` *(全栈 `e2e_conv/`)* | `✅*` *(优先 55 图，受限走单头像兜底)* | `✅` (`F2F001/004/007`) |
| **HeyGen LiveAvatar** `$^\S$` | `Custom` | `✅` *(LITE 24kHz 直驱)* | `✅` *(对 `portrait_main.png`)* | `✅` *(FULL `e2e_conv/`)* | `✅` *(FULL `e2e_conv/`)* | `✅*` *(优先 55 图，受限走单头像兜底)* | `✅` (`F2F001/004/007`) |
| **AptAvatar (14B)** *(开源无损)* | `Custom` | `✅` *(100% 无损)* | `✅` | `N/A` | `N/A` | `✅` *(55 图全量)* | `✅` (`F2F001/004/007`) |
| **Vidu S3-Avatar (Pro w4a8)** *(开源无损)* | `Custom` | `✅` *(官方 w4a8 无损)* | `✅` | `N/A` | `N/A` | `✅` *(55 图全量)* | `✅` (`F2F001/004/007`) |
| **TaoMate-R1 / MiniMax-H3** *(开源无损)* | `Custom` | `✅*` *(Ref2VA 文本+参考图音视频同生)* | `✅` | `✅*` *(Ref2VA 自生音色一致性)* | `✅*` *(ASR 对比固定输入提示文本)* | `✅*` *(Ref2VA 固定文本提示)* | `✅` (`F2F001/004/007`) |

### 2.2 Table 2（10 列）

| 方法类别 | `Render TTFF` | `Chunk` | `E2E Resp.` | `Model FPS` | `Deliv. FPS` | `Peak VRAM` | `Min. GPU` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **5 家闭源商用系统** | `✅` *(Echo/LITE/Passthrough 热启动；Nuance 无法拆分时标 `N/A`)* | `✅*` *(SDK 规格或实测，未知 `N/A`)* | `✅` *(全栈 `e2e_conv/`；Beyond 挂统一前端)* | `N/A` | `✅` *(稳态 ≥30s)* | `N/A` *(填 $/min)* | `Cloud API` |
| **3 个重型开源（原生整机 4–8×GPU）** | `✅` *(热启动)* | `✅` | `N/A` | `✅` | `✅` | `✅` *(记录各卡峰值)* | 实测卡数 |
| **3 个重型开源（走无损 Offload / 跨机 PP）** | `N/A (offload)` | `✅*` *(官方帧块大小)* | `N/A` | `N/A (offload)` | `N/A (offload)` | `>48 / >96 GB (原生 OOM)` | 标明原生需求 |

### 2.3 Table 3（11 列）

| 方法类别 | `Tier` | `VLM Nat.` (`5×126s`) | `Blind Nat. / Stab.` (`5×126s`) | `Barge-In` (`1s/2s/5s`) | `AMC-452` (纯音频) | `Long-180s` (`ΔFaceID / Drift / Stalls`) |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| **Nuance / Tavus / Anam** | `Dyn.` | `✅` | `✅` | `✅` | `✅` *(二档，建议音频直测省费)* | `✅` (`180s`) |
| **HeyGen LiveAvatar (FULL)** | `Idle` *(实测核定)* | `✅` | `✅` | `✅` | `✅` *(二档)* | `✅` (`180s`) |
| **Beyond Presence (`*` + 统一前端)** | `Idle` *(实测核定)* | `✅` | `✅` | `✅*` *(挂统一前端)* | `✅*` *(挂统一前端)* | `✅` (`180s`) |
| **AptAvatar / Vidu S3 Pro / TaoMate-R1** | `Idle` / `Idle/Cmd` | `✅` *(5×126s)* | `✅` *(5×126s)* | `N/A` | `N/A` | `✅` (`180s`, `Stalls` 离线标 `N/A`) |

---

## 3. Table 1 逐列精确定义与目录分离规范

### 3.1 `f2f_100/`：音频直驱口型与画质评测（`Sync-C`、`Sync-D`、`Face ID`、`Blind Perceptual`）
- **输入**：`eval_ws/stimuli/portraits/portrait_main.png` + `eval_ws/stimuli/f2f_100_wav_16k/F2F001.wav ... F2F100.wav`（Core-30 精确 30 条总长 **`9.80 min`**，Full-100 总长 **`33.48 min`**）。
- **闭源平台对接模式**：`Anam` 开 `Audio Passthrough`、`Tavus` 开 `Echo Mode`、`HeyGen` 开 `LITE Mode (24 kHz)`、`Beyond` 开 `Speech-to-Video`（严禁把对话回答混进 `f2f_100/`！）。无法音频直驱的 `Nuance Labs` 须在 `run_manifest.json` 说明，从自然对话输出提取并标 `✅*`。
- **输出**：`f2f_100/F2F001.mp4 ...`（含同步音轨，原生画幅不裁脸）。
- **指标计算**：评测组统一做 **DyStream `1.6×` 头部 ROI 裁切（`512×512 @ 25 fps`）** → LatentSync `SyncNet`（`Sync-C ↑` / `Sync-D ↓`）+ InsightFace `buffalo_l` @ 2 FPS（`Face ID ↑`）；并固定取 `F2F001/004/007.mp4` 匿名交 5 路 Gemini Ultra 评 `Blind Clarity / Nat. (1–10)`。

### 3.2 `e2e_conv/`：全栈对话独立目录（专测 `Voice ID`、`WER (%)` 与 Table 2 `E2E Resp.`！）
- **为什么独立目录？** 避免与 `f2f_100/` 的音频直驱透传文件冲突！
- **输入**：在全栈对话模式下，依次用语音向助手提问 **10 个标准对话问题**（中文平台用 `eval_ws/stimuli/f2f_100_wav_16k/` 中的前 10 条 Core-30 音频作为用户提问或标准 10 问；纯英文平台用英文 10 问并在 `run_manifest.json` 设 `language_mode: "en_only_platform"`）。
- **输出**：`e2e_conv/conv_01.mp4 ... conv_10.mp4` + `e2e_conv/e2e_conv_log.jsonl`，每行记录：
  ```json
  {"case_id": "conv_01", "assistant_text": "平台 LLM 本轮输出的完整回复文本（作为 TTS-WER 参考文本）", "interrupted": false, "t_utterance_end_ms": 10000.0, "t_first_audio_ms": 11250.0, "t_first_video_ms": 11380.0}
  ```
- **指标计算**：
  - **`Voice ID ↑`**：`WavLM-Base-Plus-SV` 计算每轮生成语音与 `stimuli/audio/ref_voice_zh_5s_16k.wav`（自定义克隆音色）或与 `conv_01.mp4` 自身首句（闭源固定音色）的余弦相似度均值；
  - **`WER (%) ↓`**：`SenseVoiceSmall`（中文）/ `Whisper-large-v3`（英文）转写生成音频，与该轮 **`assistant_text`** 对比算 CER/WER；**硬规则：严格剔除 `"interrupted": true` 的回合**。

### 3.3 `streameval_human55/`：冻结 55 条真人写实题（`Quality`、`Stability`、`A–V Sync`）
- **输入**：严格按 `manifests/streameval_human_aligned_manifest.jsonl`（**25 条 `avatar_performance` 说话 + 30 条 `conversational_avatar` 倾听**），每题素材位于 `eval_ws/stimuli/streameval_human55/<cid_slug>/`（如 `sa_v1_061_avatar_performance/portrait.jpg` + `audio_01_*.wav ...`）。
- **目标时长与音频规则（与 `verify_submission.py` 100% 一致）**：
  - **输出文件名**：`streameval_human55/<cid_slug>.mp4`（将 `case_id` 的 `.` 全换成 `_`）；
  - **`avatar_performance`（25 条说话题）**：将目录内 `audio_01_*.wav ...` 按序号无缝拼接为单条驱动音频（总长即 `audio_total_s`，范围 `1.04 s – 14.56 s`；需要 16 kHz 则无损重采样严禁变速），驱动生成**必带非静音音轨**的视频（`verify_submission.py` 按逐题 `0.85 × audio_total_s` 核验时长，绝不误杀短片段！）；
  - **`conversational_avatar`（30 条倾听题）**：全栈/双流系统将 `audio_01_*.wav ...` 作为用户讲话输入并把对齐用户音轨混入成片；单流纯渲染器用等长（`audio_total_s`）纯静音驱动生成静默倾听视频。
- **商业平台头像名额受限兜底规则**：若闭源平台 Developer 档不支持上传 55 张自定义人像（例如 `Beyond Build` 仅 1 个自定义形象、`Nuance` 仅固定形象），统一用该平台的 `portrait_main`（或默认 `ref_persona`）跑完全部 55 条音频，并在 `run_manifest.json` 设 `"streameval_portrait_mode": "single_avatar_quota_fallback"`，表注透明说明。
- **统一裁判**：所有方法回传后，由评测组统一运行**同一套本地多模态裁判（OmniJEV / Qwen-VL v2 结构化 5 秒切片裁判，严格对齐 `manifests/streameval_official_anchors.json` 提示词）**出分，绝不混用两套裁判。

---

## 4. Table 2 逐列精确定义与时间戳锚点

> **冷热分离铁律**：建连/加载模型后必须先跑 **1 轮热身（Warmup）** 并丢弃，热身轮绝不计入统计。

| 字段 / 列名 | 精确时间戳锚点与计算公式 |
|---|---|
| **`Render TTFF (s) ↓`** | `median((t_first_video_ms - t_request_sent_ms) / 1000)`。<br>• 音频直驱/流式透传模式：`t_request_sent_ms` = **首包驱动音频（或文本指令）发出时刻**，`t_first_video_ms` = 收到对应第 1 帧解码 RGB 视频帧时刻；<br>• 无法拆分渲染层的纯端到端闭源（如 `Nuance Labs`）：填 `N/A`，只报 `E2E Resp.`；<br>• 无损 Offload/PP 开源模型：填 `N/A (offload)`。 |
| **`Chunk (s) ↓`** | 流式生成帧块时长（如 5 帧 @ 25fps = `0.20 s`）；闭源按 SDK 规格或实测帧包突刺间隔填写，未知标 `N/A`。 |
| **`E2E Resp. (s) ↓`** | **`mean((t_first_audio_ms - t_utterance_end_ms) / 1000)`**（来自 `e2e_conv/`，同时在 JSON 记 `first_media_boundary_s = (max(t_first_audio_ms, t_first_video_ms) - t_utterance_end_ms) / 1000`）。`t_utterance_end_ms` = 用户最后一个有效语音采样发出时刻（不含尾段静音）。 |
| **`Model FPS ↑`** | 开源原生模型总帧数 / 纯模型 GPU 计算耗时；闭源与 Offload 标 `N/A`。 |
| **`Deliv. FPS ↑`** | **仅在 ≥30 秒稳态流上计算**（`listening_5x126s` / `long_180s`，严禁混入短 F2F 片段！）：`(len(frame_pts_ms) - 1) / ((frame_pts_ms[-1] - frame_pts_ms[0]) / 1000)`。 |
| **`Peak VRAM (GB) ↓`** | 开源原生全栈峰值显存；闭源标 `N/A`（记 `$/min`）；原生 OOM 标 `>48 GB` / `>96 GB`。 |

---

## 5. Table 3 逐列精确定义与防作弊锁定

### 5.1 `listening_5x126s/`：主动倾听（`Tier`、`VLM Nat.`、`Blind Nat.`、`Blind Stab.`）
- **输入**：`stimuli/portraits/five_faces/p1.png ... p5.png`（`Fixed` 平台重复测 5 次独立会话）+ `stimuli/audio/listen_user_126s_16k.wav`（`126.0 s`，严禁虚拟麦克风二次加增益削波）。
- **全栈闭源平台统一系统提示词（强制锁定，防止乱插话破坏公平）**：
  > `"You are in active-listening mode. Listen attentively to the user's continuous story with natural facial expressions, nodding, and eye contact. Do NOT speak, interrupt, or talk over the user until the user explicitly says 'Now please respond'."`
- **零偏移对齐铁律**：录制完成后必须裁掉 WebRTC 建连/热身前导帧，确保 **`p1.mp4` 的 `t = 0.000 s` 严格对应 `listen_user_126s_16k.wav` 的 `t = 0.000 s`**，且总时长 **`≥ 120.0 s`**（保证 `[10–24s, 23–37s, 102–116s]` VLM 活跃窗 — 固定论文协议含 1s 重叠 — 与 `[10–30s]+[104–110s]` 26s 双盲片段完全准确！）。

### 5.2 `barge_in/`：实时打断（`Stop Lat.`、`Resp. Lat.`、`Succ. / Echo`）
- **冻结打断素材（严禁各用各的录音！）**：
  - **长回复触发语**：`中文平台` 向助手提问 `"请用至少 30 秒详细讲一段关于太阳系八大行星的科普介绍。"`；`纯英文平台` 提问 `"Please give a detailed 30-second introduction to the eight planets of our solar system."`
  - **冻结打断语音（精确 3.000 s）**：中文平台截取 `stimuli/audio/zh_15s_16k.wav` 前 `3.000 s`（纯英文平台截取 `stimuli/audio/en_15s_16k.wav` 前 `3.000 s`），分别在助手开口后 **`1.0 s`、`2.0 s`、`5.0 s`** 注入。
- **精确时间戳与 `barge_in/barge_in_report.json` 标准格式**（直接调用 `capture_closed_api_template.py:write_bargein_report()` 生成）：
  - `stop_lat_ms = t_assistant_stop_ms - t_interrupt_sent_ms`（从打断音频开始注入 → 助手停声毫秒数）；
  - `resp_lat_s = (t_next_reply_first_audio_ms - t_interrupt_utterance_end_ms) / 1000`（从 `3.000 s` 打断语音**播完时刻** → 助手新回复首包音频秒数）；
  - JSON 根结构：`{"schema_version": "barge_in_report/1.1", "trials": [{...}, {...}, {...}], "summary": {"stop_lat_ms_mean": ..., "resp_lat_s_mean": ..., "success_rate_pct": ..., "echo_self_trigger_total": ...}}`。

### 5.3 `amc_452/`：端到端音频对话（`ARS / Micro %`）
- **素材准备**：运行 `python3 scripts/prepare_amc_452.py --manifest ./eval_ws/manifests/amc_452_manifest.jsonl --out-dir ./eval_ws/stimuli/amc_452_audio_pack_v1` 自动拉取官方 `ScaleAI/audiomc` 并转成 16 kHz 单声道 WAV。
- **多轮历史回放口径（务必如实标注 `replay_mode`）**：
  - **优先口径 (`teacher_forced_history`)**：若平台支持通过 API 注入前 `1..K-1` 轮历史（用户轮喂音频、助手轮填 `assistant_transcript`），最终轮 `K` 喂原始音频获取回复；
  - **实时闭环兜底 (`live_open_loop`)**：若闭源平台不支持注入历史助手回复，则按轮依次喂入 `turns[0..K-1]` 全部原始用户音频，取最后一轮回复并在 `predictions.jsonl` 标注 `"replay_mode": "live_open_loop"`。
- **预算提醒**：`amc_452` 仅用户原始音频总长就达 **`902.3 分钟`（15.04 小时）**！若闭源平台支持**只调其底层同款语音对话 API（不开视频流）**，允许纯音频跑 AMC-452 并标注 `"audio_brain_only": true`，可省 80% 以上视频渲染费用。
- **硬铁律**：`amc_452/predictions.jsonl` 每行必须包含 `"input_mode": "raw_audio_only"`（`verify_submission.py` 硬查）。

### 5.4 `long_180s/`：3 分钟长时稳态（`ΔFace ID`、`A/V Drift`、`Stalls`）
- **输入**：`stimuli/portraits/portrait_main.png`（`Fixed` 用 `ref_persona.png`）+ `stimuli/audio/long_180s_zh_16k.wav`（`180.0 s`）。
- **防误测卡顿铁律（重要！）**：`long_180s/telemetry_180s.json` 中的 `frame_pts_ms` 数组在实时 WebRTC 平台上**必须记录接收端收到每一帧新解码画面的挂钟毫秒时间戳**（严禁拿 FFmpeg 转码后的恒定帧率 CFR 容器 PTS 冒充，否则网络卡顿会被补帧掩盖！）；离线/Offload 开源模型实时 `Stalls` 标 `N/A (offline/offload)`，仅评 `ΔFace ID` 与 `A/V Drift`。

---

## 6. 一键硬门控验收与打包回传

```bash
# 1. 跑完后先做严格自检（自动拒收 FILL_ME 占位符、空目录、黑屏、短片段、静音说话）
python3 scripts/verify_submission.py \
  --submission-dir ./submissions/<system_id> \
  --kit-dir ./eval_ws \
  --eval-scope closed_full \
  --tier core

# 2. 通过后一键防密钥扫描并打包回传（将 .tar.gz 交回评测组统一出分入表）
bash scripts/pack_submission.sh ./submissions/<system_id> ./eval_ws closed_full core
```
