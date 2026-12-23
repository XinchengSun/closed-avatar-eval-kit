# Fair Avatar Evaluation Kit (v1.1) — 拿来即部署开跑总入口

> **公开免登录统一评测包**：涵盖论文 **Table 1（11 列）/ Table 2（10 列）/ Table 3（11 列）** 的逐列评测定义、可测性总矩阵、冻结题库、硬门控验收脚本，同时支持：
> 1. **5 家闭源商用实时数字人**：`Nuance Labs`、`Tavus CVI`、`Beyond Presence (*)`、`Anam`、`HeyGen LiveAvatar`
> 2. **3 个重型开源模型 100% 数值无损复现**：`AptAvatar (14B)`、`TaoMate-R1 / MiniMax-H3`、`Vidu S3-Avatar (Pro w4a8)`
> 3. **我方参照单卡实时全双工架构（`GPT-Live` 优化版 5 组件 Infra）** 与主动倾听稳压指南

---

## 0. 两条不可动摇的铁律

1. **100% 公平对比**：题库由 `manifests/SHA256SUMS.txt` 冻结，严禁换题/挑题/跳过失败样本；严禁提前私自裁脸（统一头部 `1.6×` ROI 裁切由评测脚本对所有方法一致执行）；模块化纯视频 API（`Beyond Presence *`）端到端必须挂同一套前端；`StreamEval` 只跑冻结真人 `Human-55`；`AMC-452` 仅喂原始音频严禁喂文本。
2. **100% 数值无损复现别人方法**：严禁降低官方分辨率、减少去噪步数、关闭 CFG 或私加有损量化。显存受限时仅允许 **100% 位级无损方案**（逐块 CPU Offload / 阶段解耦 / 跨卡或跨机 TCP 流水线并行），并在 Table 2 如实标注 `N/A (offload/PP)` 与原生显存 OOM 门槛。

---

## 1. 拿到直接部署开跑（3 步极速上手）

### Step 1：拉取本仓库与冻结题库（任意机器免登录）

```bash
git clone https://github.com/XinchengSun/closed-avatar-eval-kit.git
cd closed-avatar-eval-kit

# 0) 闭源商业平台高精简代表档（~102 MB，推荐！18–20 分钟/平台，含 F2F Core-15 + E2E-6 + StreamEval-12 + 126s/180s/Barge-In）
bash scripts/pull_eval_kit.sh --tier compact --dest ./eval_ws

# 1) 快速试跑包（~19 MB: 含 F2F Core-30 + 5x126s + 180s + 全部脚本与清单，不含 StreamEval Human-55）
bash scripts/pull_eval_kit.sh --tier core --dest ./eval_ws

# 2) 完整视觉包（~151 MB，重型开源复现用此档！包含完整 F2F-100 + StreamEval Human-55 全部 239 素材）
bash scripts/pull_eval_kit.sh --tier full --dest ./eval_ws
```

### Step 2：按你负责的赛道直读对应手册

| 你要跑什么？ | 必读文档（零歧义操作手册） |
|---|---|
| **先看懂三张表每一列怎么测、能不能测** | **[`docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md`](docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md)** *(权威总规：Table 1/2/3 全 32 列定义 + 全系统可测性矩阵 + 输入输出精确命名)* |
| **部署并无损跑 3 个重型开源模型** (`AptAvatar 14B` / `TaoMate-R1` / `Vidu S3 Pro`) | **[`docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md`](docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md)** *(真实单组件权重大小 + 1×/2×24–48GB GPU 逐层 Offload / 两阶段解耦 / 多机 TCP 流水线实操)* |
| **对接并测评 5 家闭源商用平台** (`Anam` / `Beyond Presence` / `Tavus` / `HeyGen` / `Nuance`) | **[`docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md`](docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md)** *(REST/WebRTC 接口、Audio Passthrough/Echo/LITE 模式、16k/24k PCM 规范、2025–2026 精确美元预算)* |
| **了解我方 5 组件 `GPT-Live` 全双工架构与模块化对齐规则** | **[`FAIR_EVAL_PROTOCOL.md`](FAIR_EVAL_PROTOCOL.md)** |
| **主动倾听麦克风稳压实证提醒、根因与 `v2.1` 升级脚本 + 实录视频** | **[`docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md`](docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md)** · [`scripts/adaptive_mic_leveler.py`](scripts/adaptive_mic_leveler.py) · [`media/gpt_live_duplex_leveling_demo.mp4`](media/gpt_live_duplex_leveling_demo.mp4) |

### Step 3：初始化目录 → 跑完推理 → 硬门控质检打包回传

```bash
# 例 A：闭源商用平台（如 anam，先跑 Core 档）
python3 scripts/capture_closed_api_template.py \
  --system anam --avatar-mode custom --tier core --kit-dir ./eval_ws --out-dir ./submissions/anam --init-only
# 1) 编辑 ./submissions/anam/run_manifest.json 填完所有真实参数（删掉 FILL_ME）
# 2) 采集 MP4 + telemetry JSON 后一键硬门控质检并打包回传：
bash scripts/pack_submission.sh ./submissions/anam ./eval_ws closed_full core

# 例 B：开源重型无损模型（如 aptavatar_14b / taomate_r1 / vidu_s3_pro）
python3 scripts/capture_closed_api_template.py \
  --system aptavatar_14b --avatar-mode custom --execution-mode block_cpu_offload_lossless \
  --tier full --kit-dir ./eval_ws --out-dir ./submissions/aptavatar_14b --init-only
# 1) 编辑 run_manifest.json 填完上游 commit SHA / 官方步数 / 分辨率
# 2) 跑完 100% 无损推理后一键硬门控质检并打包回传：
bash scripts/pack_submission.sh ./submissions/aptavatar_14b ./eval_ws open_heavy_lossless full
```

---

## 2. Direct Release v1.0 冻结题库直链（免登录）

> **⚠️ 版本提醒**：下方 Release `v1.0` 压缩包存放**永久冻结的原始音视频素材与清单**；请优先使用 `bash scripts/pull_eval_kit.sh` 自动拉取（它会自动用 `main` 分支最新的 **`v1.1` 文档与硬门控脚本** 覆盖旧版 `v1.0` 脚本）。若手动下载压缩包，**务必运行本 git 仓库 `main` 分支下的 `scripts/`**！

| Bundle | 内容 | 下载 |
|---|---|---|
| **6 Real Portrait PNGs (Direct in `main`)** (~4.65 MB) | 实体 `portrait_main.png` (941×1672) + `five_faces/p1..p5.png` (512×512)，已直接提交至仓库 `stimuli/portraits/`（`100644` 实体文件） | [`stimuli/portraits/`](https://github.com/XinchengSun/closed-avatar-eval-kit/tree/main/stimuli/portraits) |
| **Scripts + All Frozen Manifests** (~876 KB) | 全部冻结 JSON/JSONL 清单 + `SHA256SUMS.txt` | [closed_eval_scripts_and_manifests.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/closed_eval_scripts_and_manifests.tar.gz) |
| **Tier-1 Core Stimuli Pack** (~18.3 MB) | `portrait_main.png`, `five_faces/p1..p5.png`, `ref_voice_zh_5s_16k.wav`, `F2F Core-30`, `listen_user_126s_16k.wav`, `long_180s_zh_16k.wav` | [stimuli_core_pack.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_core_pack.tar.gz) |
| **F2F-100 Full Audio Pack** (~48.7 MB) | 全部 100 条冻结 16 kHz PCM WAV (`F2F001.wav` – `F2F100.wav`) | [stimuli_f2f_full100.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_f2f_full100.tar.gz) |
| **StreamEval Human-55 Pack** (~82.9 MB) | 精确 55 条真人写实题（25 说话 + 30 倾听，0 动漫/动物，239 文件） | [stimuli_streameval_human55.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_streameval_human55.tar.gz) |

> **已解压旧版 `stimuli_core_pack.tar.gz` 的一行解阻命令**（直接清除 6 个失效软链并覆盖为 `main` 分支实体 PNG，在你的 `eval_ws` 目录执行）：
> ```bash
> mkdir -p stimuli/portraits/five_faces && for f in portrait_main.png five_faces/p1.png five_faces/p2.png five_faces/p3.png five_faces/p4.png five_faces/p5.png; do rm -f "stimuli/portraits/$f" && curl -fsSL "https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/stimuli/portraits/$f" -o "stimuli/portraits/$f"; done
> ```
>
> **AMC-452（Audio MultiChallenge, 452 会话）**：从官方 HuggingFace [`ScaleAI/audiomc`](https://huggingface.co/datasets/ScaleAI/audiomc) 拉取原始音频并与 `manifests/amc_452_manifest.jsonl` 对齐（**严禁喂入文本转录**）。
