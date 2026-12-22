# 闭源商用数字人模型（5 家）独立测评方案与预算决策书

> **目标**：在**公平对比、无损复现、零浪费**的前提下，将论文三张表中的 5 家闭源商用系统单独列出，明确**哪几家可测、每一列指标测不测及怎么测、精确预算、标准执行步骤**。  
> **成本边界**：所有离线视觉与语音指标（SyncNet / ArcFace / WavLM-SV / SenseVoice / 本地 OmniJEV / 本地 Qwen3-Omni-30B）均在评测端统一免费出分（**打分费 = `$0`**）；费用**仅包含**各平台当月最低去水印套餐（采完即取消自动续费）。

---

## 一、核心思路（4 条原则）

1. **只测架构原生能力，不外挂拼装**：
   - 全栈系统（Anam / Tavus / HeyGen / Nuance）分别测直驱渲染（Table 1/2）与原生全栈对话、聆听、打断（Table 1/2/3）。
   - 纯 Speech-to-Video 渲染器（Beyond Presence）只测视频渲染相关指标，**不外挂第三方大脑冒充全双工**，对话与打断列统一填 `N/A`。
2. **零水印、零截断进论文**：
   - Free / Sandbox 档**仅用于 Phase 0（`$0` 工程冒烟）**，排净鉴权、采样率、分片字节上限、码率爬坡与中文 STT 隐患；**正式论文数据全部来自去水印付费档**。
3. **砍掉不公平且纯烧钱的项**：
   - **`AMC-452`**（原始用户音频总长 15 小时）：按视频分钟计费单平台需 `$270–$650+`，且实际测的是外挂第三方 LLM 推理能力 → **5 家统一填 `N/A`，立省 `$500–$750+`**。
   - **Table 2 `Chunk (s)`**：WebRTC 播放平滑缓冲掩盖服务端真实分块，客户端无法客观测量 → **5 家统一填 `N/A`**。
4. **纯无头 Python CLI + 断点续跑 + 预算熔断**：
   - 5 家全部使用无头 Python CLI 采集（零浏览器人工操作），内置 `CheckpointLedger`（中断不重复计费）、`BudgetGuard`（超预算自动熔断）及按单次会话上限自动切片（零中途断线）。

---

## 二、5 家平台可行性、实测状态与精确账单

| 平台 | 架构与头像能力 | 国内直连实测 | `$0` 冒烟门禁状态 | 需购套餐 & 额度 | 全量消耗（含 15% 冗余） | 实付费用 |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **Anam** (`Cara-4.1`) | 全栈（唯一无限单图 Custom） | ✅ **`~83 ms`** | 免费 30m 冒烟（验 24 kHz Passthrough + 原生 `send_user_audio` + 分辨率） | **Explorer**（250m、去水印、10m/次） | 86–105 min | **`$49`** |
| **Tavus CVI** (`Phoenix/PAL`) | 全栈（Fixed 预设形象） | ✅ **`~161 ms`** | ✅ Echo `F2F001/002` 已实录真 MP4（`1280×714`, `25 FPS`, `0 stalls`）；付费前用免费余量调通中文 PAL 1 轮 | **Starter 首月 2×**（`$22` 给 120m）*保守备选 Builder `$59`（175m）* | 82–98 min | **`$22`** *(保守 `$59`)* |
| **HeyGen LiveAvatar** | 全栈 + LITE（1 张 Custom 720p） | ✅ **`~28 ms`** | ✅ Sandbox 0 积分已实录真 MP4（`1280×720`, `25.00 FPS`, `0 stalls`）；升级后先花 2 cr 过 130s `keep_alive` 门禁 | **Essential**（1,100 cr、去水印、20m/次） | 109–145 cr（仅占 13%） | **`$99`** |
| **Nuance Labs** (`Nuplex 1.0`) | 原生全双工（EN-only、Fixed） | ✅ **`~30 ms`** | ✅ 免排队可自助建 Org；建 Key 需短信验证或预充 `$10` | **Prepaid**（最低 `$10` = 100m，按秒计费） | 35–42 min | **`$10`** |
| **Beyond Presence** (`Genesis*`) | 纯 S2V 渲染器（Fixed） | ❌ **国内直连超时** | 需海外直连机器（临时云主机 `~$2`）跑 1 条免费冒烟 | **Build** `€15`（100m）*备选 Starter `€50`* | 71–85 min | **`~$17`** *(备选 `$54`)* |

### 预算组合对比

| 方案 | 包含平台 | 需额外海外机？ | 精确费用 | 定位 |
| :--- | :--- | :---: | :---: | :--- |
| **推荐方案 · 4 家主力** | Anam + Tavus + HeyGen + Nuance | ❌ 不需要 | **`$180`** *(Tavus 用 Builder 则 `$217`)* | **最稳最全**：覆盖 Custom/Fixed、中英双语、主动聆听与打断 |
| **省钱方案 · 3 家精选** | Anam + Tavus + Nuance | ❌ 不需要 | **`$81`** *(保守 `$118`)* | 预算最紧，保留 3 种代表性闭源架构 |
| **全中文双语 3 家** | Anam + Tavus + HeyGen | ❌ 不需要 | **`$170`** *(保守 `$207`)* | 不测纯英文 Nuance，全部支持中文评测 |
| **全 5 家大满贯** | 上述 4 家 + Beyond + 临时海外机 | ✅ 需海外机 `~$2` | **`$199 ~ $273`** | 论文闭源区 5 行零空缺 |

---

## 三、三张表每一列指标「测不测 / 怎么测」矩阵

> 图例：**✅** = 同题同口径直测 ｜ **⚠️** = 可测但须在论文加注口径 ｜ **🚫** = 必须填 `N/A`

### 1. Table 1：画质、唇同步、双模态身份、StreamEval、双盲观感

| 指标列 | Anam | Tavus | HeyGen | Nuance | Beyond | 评测口径与执行规则 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Avatar** | `Custom` | `Fixed` | `Custom` (720p) | `Fixed` | `Fixed` | 仅 Anam 支持无限单图 Custom；HeyGen Essential 锁定 1 张 Custom 720p |
| **Sync-C / Sync-D** | ✅ F2F-100 | ✅ F2F-100 | ✅ F2F-100 | ⚠️ EN 回复 | ✅ F2F-100 | 直驱推 `F2F001..100.wav`（按单次上限自动切 3–5 会话）；Nuance 无直驱，在 `e2e_conv` 英文回复上测 |
| **Face ID** | ✅ Custom | ⚠️ `^r` | ✅ Custom | ⚠️ `^r` | ⚠️ `^r` | Custom 对 `portrait_main.png`；Fixed 对自身中性首帧 `ref_persona.png` 算自一致（标 `^r`） |
| **Voice ID / WER (%)** | ✅ 中文10问 | ✅ 中文10问 | ✅ 中文10问 | ⚠️ 英文10问 | 🚫 `N/A` | 全栈模式输入冻结 10 条单句提问（`e2e_zh_01..10.wav`），用平台官方字幕算 WER；Beyond 无大脑填 `N/A` |
| **StreamEval（3 列）** | ✅ 55 脸 | ⚠️ `^f` 单脸 | ⚠️ `^f` 单脸 | 🚫 `N/A` | ⚠️ `^f` 单脸 | 本地 OmniJEV 统一出分；Anam 传全 55 图；Tavus/HeyGen/Beyond 合 2 会话跑完 55 条音频破 30s 低消（标 `^f`）；Nuance 无直驱填 `N/A` |
| **Blind Clarity / Nat.** | ✅ 3 条盲评 | ✅ 3 条盲评 | ✅ 3 条盲评 | ⚠️ EN 3 条 | ✅ 3 条盲评 | 与开源基线完全同款 5 独立 Gemini 双盲打分 |

### 2. Table 2：实时延迟、吞吐与硬件成本

| 指标列 | Anam | Tavus | HeyGen | Nuance | Beyond | 评测口径与执行规则 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#Params / Model FPS / VRAM** | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 闭源云端服务未公开服务端参数与显存 |
| **Reso.** | `768p` (实测验) | `720p/1080p` | `720p` | `720p` | `1080p` | 按实录 MP4 实际分辨率填写（Tavus Free 实测 `1280×714`） |
| **Render TTFF (s)** | ✅ 热起音 | ✅ 热起音 | ✅ 热起音 | 🚫 `N/A` | ✅ 热起音 | 直驱首块发出 → 实收持续音频起音（剔除空闲眨眼误触发），附注直连 `wan_rtt_ms`；Nuance 无直驱填 `N/A` |
| **Chunk (s)** | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | WebRTC 播放平滑缓冲掩盖服务端分块，5 家统一 `N/A` |
| **E2E Resp. (s)** | ✅ 中文10问 | ✅ 中文10问 | ✅ 中文10问 | ⚠️ EN10问 | 🚫 `N/A` | 全栈用户语尾 → 助手首音均值；Beyond 无大脑填 `N/A` |
| **Deliv. FPS** | ✅ 180s | ✅ 180s | ✅ 180s | ✅ 180s | ✅ 180s | 接收端去重唯一解码帧挂钟时间戳（不用 FFmpeg CFR PTS） |

### 3. Table 3：主动聆听、打断、多轮对话与 180s 长程稳定性

| 指标列 | Anam | Tavus | HeyGen | Nuance | Beyond | 评测口径与执行规则 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier** | `Dyn.` | `Dyn.` | `Idle` | `Dyn.` | `Idle` | 按实际聆听是否对用户人声做动态响应分类 |
| **VLM Nat. / Blind Nat. / Stab.** | ✅ 5×126s (5脸) | ✅ 5×126s | ✅ 5×126s | ⚠️ EN 5×126s | ✅ 5×126s | 双轨录制：单存 `telemetry/p{i}_avatar_rx.wav` 审校抢话，同时把 `t=0` 驱动人声混入 MP4（与开源基线同口径）；Nuance 轮换 stock 形象跑 5 次 |
| **Barge-In（3 列）** | ⚠️ 客户端感知 | ⚠️ 客户端感知 | ⚠️ 客户端感知 | ⚠️ EN 感知 | 🚫 `N/A` | 1s/2s/5s 真打断；脚注明确区分云端 WebRTC 客户端感知停止延迟 vs `Ours` 内部 `1.1 ms`（同时补报 `Ours` 客户端 VAD 延迟）；Beyond 无大脑填 `N/A` |
| **AMC-452** | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 🚫 `N/A` | 452 会话总长 15 小时，视频计费纯烧钱且测第三方 LLM，统一 `N/A` |
| **180s ΔFace ID / Drift / Stalls** | ✅ 180s | ✅ 180s | ✅ 180s | ⚠️ EN 185s | ✅ 180s | 连续单会话；HeyGen 每 45s 发 `session.keep_alive` 破 120s 超时；Nuance 每 45s 注入 1 段冻结英文故事 prompt 维持 185s |

---

## 四、已完成的工程底座与实测排雷

所有采集脚本、验收工具与冻结素材已发布至公开评测仓库 **`https://github.com/XinchengSun/closed-avatar-eval-kit`**（`main` 分支 `fcf3764`），任意 Linux / macOS 机器均可一键拉取运行：

- **6 个纯无头 Python 采集脚本**（`scripts/closed_eval/`）：`common_recorder.py` + `run_closed_{anam, tavus, heygen, nuance, beyond}.py`；
- **11 处质检与出分脚本修复**：`verify_submission.py` / `capture_closed_api_template.py` / `score_closed_submission.py` 升级至 `v1.2`；
- **29 个新增冻结小音频（SHA-256 锁定）**：中英文 `e2e_10_prompts`、中英文 30s 打断触发词、Nuance 126s 英文聆听及 4 段 180s 英文故事 prompt；
- **Phase 0（`$0`）真机实测已提前排掉 5 个真实工程坑**：
  1. Linux GPU 容器下 LiveKit WebRTC 默认调用 NVDEC 易触发 `SIGABRT` 崩溃 → 强制 `CUDA_VISIBLE_DEVICES=""` 软解解决；
  2. `daily-python==0.40.0` 的 `set_audio_renderer` 不支持 `channels=` → 已修正并在回调中自动下混单声道；
  3. 空闲微晃/眨眼会误触发下脸 ROI 假起音 → 热连接 `Render TTFF` 改以持续实收音频起音为主锚点；
  4. Tavus 进房前 2 秒 WebRTC 码率爬坡仅 `640×356` → 进房预热延长至 `4.0 s` 并按窗口最高分辨率编码；
  5. Tavus PAL 默认英文 STT 对中文无响应 → 付费前须先用免费余量显式配置中文 STT 并测通 1 轮。

---

## 五、标准执行流程（4 步闭环，任意机器直接跑）

```bash
# 0. 拉取仓库与冻结题库 + 零成本环境自检
git clone https://github.com/XinchengSun/closed-avatar-eval-kit.git && cd closed-avatar-eval-kit
bash scripts/pull_eval_kit.sh --tier full
python3 scripts/closed_eval/test_closed_eval_e2e.py
```

1. **Step 1 · 完成最后 2 项 `$0` 免费冒烟**（花 `$0` 确认 100% 畅通后再付钱）：
   - Anam 免费 30m 冒烟：`python3 scripts/closed_eval/run_closed_anam.py --mode smoke --kit-dir . --out-dir ./submissions/anam_smoke`
   - Tavus 中文 PAL 1 轮复测：确认开口说中文并成功记录官方字幕。
2. **Step 2 · 按拍板组合开通对应月付档（采完即关自动续费）**：
   - HeyGen 升级 Essential 后**先花 2 cr 跑 130s 保活门禁**：`python3 scripts/closed_eval/run_closed_heygen.py --mode keepalive-gate --kit-dir . --out-dir ./submissions/heygen_ka`
3. **Step 3 · 一键全量采集 + 硬门禁验收**（自带断点续跑与预算熔断）：
   ```bash
   python3 scripts/closed_eval/run_closed_<platform>.py --mode prod --tier full --kit-dir . --out-dir ./submissions/<platform>
   python3 scripts/verify_submission.py --submission-dir ./submissions/<platform> --kit-dir . --tier full
   bash scripts/pack_submission.sh ./submissions/<platform> . auto full
   ```
4. **Step 4 · 回传 `.tar.gz` 统一出分并回填论文三表**（SyncNet / ArcFace / WavLM-SV / SenseVoice / 本地 OmniJEV / 本地 Qwen3-Omni-30B / 5 Gemini 双盲）。
