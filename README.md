# Fair Avatar Evaluation Kit (v1.3) — 拿来即部署开跑总入口

> **公开免登录统一评测包**：涵盖论文 **Table 1（11 列）/ Table 2（10 列）/ Table 3（11 列）** 的逐列评测定义、可测性总矩阵、冻结题库、低内存无头采集脚本（180s 峰值 `< 30 MB` 内存）、硬门控质检与防密钥泄露打包脚本，同时支持：
> 1. **5 家闭源商用实时数字人**：`Tavus CVI`、`HeyGen LiveAvatar`、`Nuance Labs`、`Anam (Cara-4.1 Express)`、`Beyond Presence (Genesis*)`
> 2. **3 个重型开源模型 100% 数值无损复现**：`AptAvatar (14B)`、`TaoMate-R1 / MiniMax-H3`、`Vidu S3-Avatar (Pro w4a8)`
> 3. **我方参照单卡实时全双工架构（`GPT-Live` 优化版 5 组件 Infra）** 与主动倾听稳压指南

---

## 0. 两条不可动摇的铁律

1. **100% 公平对比**：题库由 `manifests/SHA256SUMS.txt`（6 项）与 `manifests/SHA256SUMS_CLOSED_EXTRA.txt`（29 项）双重冻结，严禁换题、挑题或静默跳过失败样本；严禁提前私自裁脸（统一头部 `1.6×` ROI 裁切由中心评测管线对所有方法一致执行）；纯视频渲染 API（`Beyond Presence *`）端到端对话与打断统一记 `N/A`；`StreamEval` 只跑冻结真人子集；`AMC-452` 闭源五家统一记 `N/A`。
2. **100% 数值无损复现别人方法**：评测开源模型时严禁降低官方分辨率、减少去噪步数、关闭 CFG 或私加有损量化。显存受限时仅允许 **100% 位级无损方案**（逐块 CPU Offload / 阶段解耦 / 跨卡或跨机 TCP 流水线并行），并在 Table 2 如实标注 `N/A (offload/PP)` 与原生显存 OOM 门槛。

---

## 1. 拿到直接部署开跑（3 步极速上手）

### Step 1：拉取本仓库与冻结题库（任意机器免登录）

```bash
git clone https://github.com/XinchengSun/closed-avatar-eval-kit.git
cd closed-avatar-eval-kit
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements_closed_eval.txt

# 0) 闭源商业平台高精简代表档（~112 MB，推荐！17–19 分钟/平台，含 F2F Core-15 + E2E-6 + StreamEval-12 + 126s/180s/Barge-In）
bash scripts/pull_eval_kit.sh --tier compact --dest ./eval_ws

# 1) 快速试跑包（~24 MB：含 F2F Core-30 + 5x126s + 180s + 全部脚本与清单，不含 StreamEval Human-55）
bash scripts/pull_eval_kit.sh --tier core --dest ./eval_ws

# 2) 完整视觉包（~160 MB，重型开源复现用此档！包含完整 F2F-100 + StreamEval Human-55 全部 239 素材）
bash scripts/pull_eval_kit.sh --tier full --dest ./eval_ws
```

### Step 2：运行采集（闭源 5 家已实现单 Key 自动化，零手改 `run_manifest.json`）

```bash
# 例 A：闭源商业平台高精简档（以 Tavus 为例；其余 4 家详见 docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md）
export TAVUS_API_KEY="<你的Key>"
python3 eval_ws/scripts/closed_eval/run_closed_tavus.py \
  --mode prod --tier compact --tasks t1,t3,t6 --kit-dir ./eval_ws --out-dir ./submissions/tavus
# 切换第 2 个免费账号 Key 后继续写入同一 --out-dir（自动断点续跑）：
export TAVUS_API_KEY="<账号2的Key>"
python3 eval_ws/scripts/closed_eval/run_closed_tavus.py \
  --mode prod --tier compact --tasks t2,t4,t5 --kit-dir ./eval_ws --out-dir ./submissions/tavus

# 例 B：开源重型无损模型（如 aptavatar_14b / taomate_r1 / vidu_s3_pro）
python3 scripts/capture_closed_api_template.py \
  --system aptavatar_14b --avatar-mode custom --execution-mode block_cpu_offload_lossless \
  --tier full --kit-dir ./eval_ws --out-dir ./submissions/aptavatar_14b --init-only
# 补全 run_manifest.json 中的上游 commit SHA / 官方步数 / 分辨率后跑推理
```

### Step 3：一键硬门控质检 + 防密钥泄露扫描 + 无压缩 `.tar` 归档回传

```bash
# 闭源高精简档（<eval_scope> 可填 auto，脚本自动识别 closed_full / closed_modular / closed_e2e_only）
bash eval_ws/scripts/pack_submission.sh ./submissions/<system_id> ./eval_ws auto compact

# 重型开源全量档
bash eval_ws/scripts/pack_submission.sh ./submissions/aptavatar_14b ./eval_ws open_heavy_lossless full
```

---

## 2. 按赛道直读对应手册

| 你要跑什么？ | 必读文档 |
|---|---|
| **闭源 5 家高精简代表档 (`--tier compact`) 快速执行与预算总览** | **[`docs/CLOSED_SOURCE_TASK_OUTLINE.md`](docs/CLOSED_SOURCE_TASK_OUTLINE.md)** · **[`docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md`](docs/CLOSED_SOURCE_COMMERCIAL_EVAL_GUIDE.md)** |
| **先看懂三张表每一列怎么测、能不能测** | **[`docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md`](docs/THREE_TABLES_EXACT_BENCHMARK_SPEC.md)** *(权威总规：Table 1/2/3 全 32 列定义 + 输入输出精确命名)* |
| **部署并无损跑 3 个重型开源模型** (`AptAvatar 14B` / `TaoMate-R1` / `Vidu S3 Pro`) | **[`docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md`](docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md)** |
| **了解我方 5 组件 `GPT-Live` 全双工架构与公平协议** | **[`FAIR_EVAL_PROTOCOL.md`](FAIR_EVAL_PROTOCOL.md)** |
| **主动倾听麦克风稳压实证与 `v2.1` 升级脚本** | **[`docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md`](docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md)** · [`scripts/adaptive_mic_leveler.py`](scripts/adaptive_mic_leveler.py) |

---

## 3. Direct Release v1.0 冻结题库直链（免登录）

> **⚠️ 版本提醒**：下方 Release `v1.0` 压缩包存放**永久冻结的原始音视频素材与清单**；请务必使用 `bash scripts/pull_eval_kit.sh` 自动拉取（它会自动用 `main` 分支最新的 **`v1.3` 文档、实体人像 PNG、闭源音频与硬门控脚本** 覆盖旧版 `v1.0` 脚本并执行 35 项 SHA-256 校验）。

| Bundle | 内容 | 下载 |
|---|---|---|
| **6 Real Portrait PNGs (Direct in `main`)** (~4.65 MB) | 实体 `portrait_main.png` (941×1672) + `five_faces/p1..p5.png` (512×512) | [`stimuli/portraits/`](https://github.com/XinchengSun/closed-avatar-eval-kit/tree/main/stimuli/portraits) |
| **Scripts + All Frozen Manifests** (~876 KB) | 全部冻结 JSON/JSONL 清单 + `SHA256SUMS.txt` | [closed_eval_scripts_and_manifests.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/closed_eval_scripts_and_manifests.tar.gz) |
| **Tier-1 Core Stimuli Pack** (~18.3 MB) | `portrait_main.png`, `five_faces/p1..p5.png`, `ref_voice_zh_5s_16k.wav`, `F2F Core-30`, `listen_user_126s_16k.wav`, `long_180s_zh_16k.wav` | [stimuli_core_pack.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_core_pack.tar.gz) |
| **F2F-100 Full Audio Pack** (~48.7 MB) | 全部 100 条冻结 16 kHz PCM WAV (`F2F001.wav` – `F2F100.wav`) | [stimuli_f2f_full100.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_f2f_full100.tar.gz) |
| **StreamEval Human-55 Pack** (~82.9 MB) | 精确 55 条真人写实题（25 说话 + 30 倾听，0 动漫/动物，239 文件） | [stimuli_streameval_human55.tar.gz](https://github.com/XinchengSun/closed-avatar-eval-kit/releases/download/v1.0/stimuli_streameval_human55.tar.gz) |
