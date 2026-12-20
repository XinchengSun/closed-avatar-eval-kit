# 闭源商用实时数字人公平评测规范与题库手册（Closed-Source Avatar Fair Eval Protocol v1.0）

> **目标**：让所有协作成员在**完全统一、不可篡改的冻结题库与公平口径**下，对 5 个闭源商用实时对话数字人系统完成采集、质检与回传，确保结果可直接与开源基线及我方单卡实时系统进行严格苹果对苹果（apples-to-apples）对比。

---

## 一、评测对象（5 个闭源商用系统）

| 系统标识 (`system_id`) | 商业平台 | 形象定制 (`Avatar`) | 架构类型 | 公平对比要求 |
|---|---|---:|---|---|
| `nuance` | **Nuance Labs (Nora / Emma)** | `Fixed` | 全栈闭源 (`S`) | 使用官方默认预设形象（Nora 或 Emma），采集首帧清晰正脸保存为 `ref_persona.png` 供 Face ID 对齐 |
| `tavus` | **Tavus CVI** | `Fixed` | 全栈闭源 (`S`) | 使用官方默认 CVI 形象，保存首帧正脸 `ref_persona.png` |
| `beyond` | **Beyond Presence (Genesis)** | `Custom` | 模块化视频 API (`*`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`；ASR–LLM–TTS 端到端链路严格对齐我方同栈（`qwen3-omni-flash` 或统一 TTS 输入） |
| `anam` | **Anam (Cara-4.1)** | `Custom` | 全栈闭源 (`S`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`（若账号仅限预设形象须在 `run_manifest.json` 如实标注 `avatar_mode="fixed"`） |
| `heygen` | **HeyGen Interactive** | `Custom` | 全栈闭源 (`S`) | 上传冻结参考图 `portrait_main.png` / `p1..p5.png`，关闭非默认美颜/降噪滤镜 |

---

## 二、三张总表逐列评测定义（每列考什么、怎么算）

### Table 1：说话质量、口型同步、双模态身份、StreamEval 与双盲感知

| 列名 | 方向 | 题库 | 精确计算口径与公平红线 |
|---|:---:|---|---|
| `Sync-C` / `Sync-D` | ↑ / ↓ | `F2F-100`（必测 Core-30，推荐 100/100） | **统一 DyStream `1.6×` 头部 ROI 裁切（`512×512 @ 25fps`，严禁拉伸与黑边）** 后跑官方 LatentSync SyncNet，消除半身/720p/1080p 构图差异 |
| `Face ID` | ↑ | `F2F-100` | 同上统一头部 ROI，InsightFace `buffalo_l` ArcFace @ 2 FPS 计算生成帧与参考人像（`Custom` 用 `portrait_main.png`；`Fixed` 用 `ref_persona.png`）余弦相似度 |
| `Voice ID` | ↑ | `F2F-100` / 实时对话 | WavLM-Base-Plus-SV 计算生成语音与参考音色（或同会话首句自一致性）余弦相似度 |
| `WER (%)` | ↓ | `F2F-100` | SenseVoiceSmall / Whisper 识别生成音频并与参考文本比对；**硬规则：严格剔除用户中途打断（interrupted）的回合** |
| `StreamEval (Quality / Stability / A–V Sync)` | ↑ / ↑ / ↑ | **冻结 `StreamEval (Human-55)`** | **仅评 55 条真人写实子集（25 说话 + 30 倾听，彻底剔除动漫/动物非真人题）**，走官方 `qwen3.8-max-0902` + `qwen3-vl-plus` 双裁判 |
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
6. **分档省预算跑法**：
   - **第一档（必跑核心闭环，预计 $15–$40 / 平台）**：`F2F Core-30` + `Active Listening 5×126s` + `Barge-In (1s/2s/5s)` + `Long-180s (1条)` + `StreamEval Human-55`；
   - **第二档（全量补齐）**：补齐 `F2F` 剩余 70 条（至 100/100）+ `AMC-452`（452 会话）。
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
  barge_in/
    bargein_1s.mp4, bargein_2s.mp4, bargein_5s.mp4
    barge_in_report.json          # stop_lat_ms, resp_lat_s, graceful, echo_self_trigger_count
  long_180s/
    long_180s_zh.mp4
    telemetry_180s.json           # frame_pts_ms, stalls_gt_200ms, av_drift_ms
  amc_452/                        # 第二档：452 会话回复音频/文本记录
    predictions.jsonl
  ref_persona.png                 # Fixed 形象平台必填（首帧清晰正脸）
```
