# 3 个重型开源模型（AptAvatar 14B / TaoMate-R1 / Vidu S3 Pro）100% 无损部署与多卡/卸载评测操作手册（v1.1）

> **核心目标**：让拥有独立 GPU 机器（单机多卡 / `48 GB GPU` / `24 GB GPU` / 跨机散卡）的协作者，在**严格 100% 数值无损（0 降分辨率、0 减步数、0 额外有损量化）**的前提下，直接部署并跑通这 3 个此前在双卡 48 GB 上原生爆显存的模型，产出可直接入 Table 1 & Table 3 的合规提交包。
>
> **⚠️ 显存硬件标注提醒**：本文凡提及 **48 GB 单卡**，均指 **48 GB 显存 GPU（如 RTX 4090-48GB 魔改/企业版、A6000 48 GB、L40S 48 GB）**；普通消费级 RTX 4090 为 **24 GB**（在 24 GB 卡上请直接走逐层 CPU Offload，峰值显存 `<20–24 GB` 同样 100% 无损可跑！）。

---

## 1. 锁定官方上游仓库、权重与超参红线（严禁私自降级！）

| 模型 (`system_id`) | 官方仓库与权重来源（HuggingFace / GitHub） | 实际推理单组件权重（已实测核对） | 官方锁定无损超参（**严禁降级**） | 原生不卸载最低卡 | **100% 无损省显存跑法** |
|---|---|---|---|---|---|
| **`aptavatar_14b`** | GitHub: AptAvatar (基于 Wan 2.1 I2V 14B + InfiniteTalk)<br>权重: `AptAvatar` (`Wan2.1_VAE` + 40 层 DiT + `chinese-wav2vec2-base` + T5) | DiT 40 层 **`35.4 GB`**（`0.88 GB`/层）+ T5 `10 GB` + VAE `0.5 GB` | `720p` (官方默认画幅)、`BF16`、官方 **`2-NFE`**、默认 CFG、固定 `seed=42` | 2×80 GB 或 4×48 GB | ① **单卡 24 GB / 48 GB 逐块 CPU Offload**（`0.88 GB`/层，峰值 **`~16–20 GB`**）；<br>② **2×48 GB 双卡 2 段流水线**（GPU0 `0..19` 层 `17.7 GB` + GPU1 `20..39` 层 `17.7 GB`，0 减速！） |
| **`taomate_r1`** | GitHub: `TaoLiveAIGC/TaoMate-H3`<br>HF: `TaoLiveAIGC/TaoMate-R1` (`4.7 GB` LoRA, rank=128, cold/warm banks) + `MiniMax-AI/MiniMax-H3` (`Ref2VA`) | `Ref2VA` 仅需 `transformer_ref` **`62 GB`**（50 层，`1.24 GB`/层）+ `text_encoder` **`63 GB`** + LoRA `4.7 GB` *(465 GB 含其余 3 套无关变体)* | `768p`、`BF16`、官方 **`3-step`** 蒸馏、官方 LoRA `alpha=128`、固定 `seed=42` | 4×48 GB 或 2×80 GB | ① **先单独跑完 `text_encoder` 缓存文本特征到盘并彻底释放 `63 GB`**；<br>② 剩下 `62 GB` DiT 在 **2×48 GB 2 段流水线**（`31 GB`/卡）或 **1×24/48 GB 逐层 Offload**（仅 **3 步**，极快！） |
| **`vidu_s3_pro`** | HF/ModelScope: `GensPI/Vidu-S3` (`avatar-pro/backbone/quantized` + `refiner/avatar/quantized` + shared `lightvae/wav2vec/audio_vae`) | 官方校准 **`w4a8` 主干 `83 GB`**（29 层 MoE，`2.86 GB`/层）+ `refiner` **`16 GB`** *(331 GB 含不用的 248 GB BF16 备份)* | `1080p`、官方 **`w4a8`** 权重、官方默认步数与 CFG（按仓库 `configs/` 零修改）、固定 `seed=42` | 4×48 GB 或 4–8×H100 | ① **DiT 与 Refiner 严格分阶段加载**（DiT 落盘 latent 后完全卸载再起 16 GB Refiner）；<br>② **单/双卡逐层 CPU Offload**（`2.86 GB`/层，峰值 `<24 GB`）或 **跨机 4×48 GB TCP 流水线并行**（每机 `~21 GB`，每步仅跨网传 `~15–30 MB` 隐藏态） |

> **关键说明**：若你有 **单机 4×48GB / 8×48GB / 4–8×H100**，优先直接跑官方原生多卡命令（可同时采集 Table 2 真实延迟/FPS/VRAM）；若只有 **1–2 张 24/48 GB 卡或非同机散卡**，用下文无损卸载/流水线方案，Table 1 & Table 3 同样 **100% 位级无损**，Table 2 如实标注 `N/A (offload/PP)`。

---

## 2. 通用前置：1 分钟拉齐冻结题库与初始化目录

```bash
git clone https://github.com/XinchengSun/closed-avatar-eval-kit.git
cd closed-avatar-eval-kit

# 先跑 Core-30 核心闭环用 --tier core (~19 MB)；全量补齐 F2F-100 + StreamEval-55 用 --tier full (~151 MB)
bash scripts/pull_eval_kit.sh --tier full --dest ./eval_ws

# 初始化标准化提交目录（自动生成 run_manifest.json 模板）
python3 scripts/capture_closed_api_template.py \
  --system aptavatar_14b \
  --avatar-mode custom \
  --execution-mode block_cpu_offload_lossless \
  --tier full \
  --kit-dir ./eval_ws \
  --out-dir ./submissions/aptavatar_14b \
  --init-only
```

---

## 3. 分模型无损部署与长视频（126s / 180s）执行规范

### 模型 ①：`AptAvatar 14B`（最先跑通，最省事）
- **上次失败根因**：官方 `--cpu_offload` 仅整模型卸载，推理时把 40 层 DiT（`35.4 GB`）一次全放进单卡，仅差 `20 MB`（`46.09 + 1.28 > 47.37 GB`）爆显存。
- **100% 无损外置 Hook 改造（零改原仓权重/精度）**：
  - **单卡 24 GB / 48 GB**：对 `model.blocks[0..39]`（每层 `0.88 GB`）挂 `register_forward_pre_hook`（移入 GPU）+ `register_forward_hook`（立刻移回 pinned CPU RAM），T5 / Wav2Vec2 / VAE 分阶段用完即下卡；
  - **2×48 GB 双卡**：`blocks[0..19]` 常驻 `cuda:0`（`17.7 GB`）、`blocks[20..39]` 常驻 `cuda:1`（`17.7 GB`），第 19→20 层边界迁移 hidden states + RoPE/temb/context，0 CPU 搬运损耗。
- **输入素材精确路径 & 长视频规范**：
  - **单条硬门控先测**：`eval_ws/stimuli/portraits/portrait_main.png` + `eval_ws/stimuli/f2f_100_wav_16k/F2F001.wav` → `submissions/aptavatar_14b/f2f_100/F2F001.mp4`；
  - **`F2F-100`**：遍历 `eval_ws/stimuli/f2f_100_wav_16k/F2F001.wav ... F2F100.wav`（一档先跑 `manifests/core30_ids.txt` 30 条）；
  - **`StreamEval Human-55`**：遍历 `eval_ws/stimuli/streameval_human55/<cid_slug>/`（25 条说话题拼接 `audio_*.wav`；30 条倾听题用等长 `audio_total_s` 静音驱动）；
  - **`Listening 5×126s` & `Long-180s`**：使用 AptAvatar 官方流式滑动窗口长视频生成（不截断、不拼接黑帧）：`Listening` 用 `p1..p5.png` + 126s 静音驱动后将 `eval_ws/stimuli/audio/listen_user_126s_16k.wav` 零偏移封装进音轨；`Long-180s` 用 `portrait_main.png` + `eval_ws/stimuli/audio/long_180s_zh_16k.wav` 连续生成 180s。

### 模型 ②：`TaoMate-R1 / MiniMax-H3`（重要：Ref2VA 为文生音视频，不是外部 WAV 口型驱动！）
- **架构口径澄清（必读！）**：`TaoMate-R1 (Ref2VA)` 是**参考图 + 文本提示词 → 同步生成视频与伴生语音**的联合音视频生成模型（不接受外部 WAV 音频直接驱动口型）。因此：
  - **说话任务（`F2F Core-30` / `StreamEval` 说话 / `Long-180s`）**：输入对应人像 + 下方锁定中性口播提示词，由模型原生同步生成带语音的视频：
    - 说话固定提示词（中文口播）：`"A photorealistic studio portrait of the person speaking clearly, naturally, and expressively to the camera in fluent Mandarin Chinese, balanced lighting, steady camera, natural eye contact and lip movement."` + 具体口播文本：
      - **`F2F`（Core-30 / Full-100）**：直接逐条读取 `manifests/f2f_100_transcripts.json` 中对应 `case_id` 的 `full_text`（与 `F2F001..F2F100.wav` 1-to-1 原文对齐，无需额外转写；在 `run_manifest.json` 注明 `taomate_ref2va_text_driven: true`，`WER` 直接拿 ASR 转写生成语音对比该 `full_text`，`Voice ID` 测跨句自一致性，`Sync-C/D` 测其原生音画同步）；
      - **`Long-180s`**：使用 `manifests/f2f_100_transcripts.json` 中的 `long_180s_fixed_prompt_zh`（配合官方 `warm` bank 连续生成至 180s）；
      - **`StreamEval` 说话（25 条）**：可对每条 `audio_*.wav` 用本地 ASR 转写或直接复述对应说话场景中文口播，并在 `run_manifest.json` 记录实际输入文本。
  - **倾听任务（`Listening 5×126s` / `StreamEval` 倾听）**：输入 `p1..p5.png` + 固定倾听提示词 `"The person sits calmly facing the camera, listening attentively with subtle natural blinking and gentle breathing, lips gently closed, silent, steady camera."`，成片封装对齐的 `listen_user_126s_16k.wav`。
- **100% 无损显存解耦跑法**：
  1. **阶段 1**：单独加载 `MiniMax-H3/text_encoder`（`63 GB`），一次性把上述少量固定提示词编码成 `.pt` 缓存在盘，随即彻底 `del text_encoder; gc.collect(); torch.cuda.empty_cache()` 腾空 63 GB；
  2. **阶段 2**：仅加载 `transformer_ref`（`62 GB`，50 层）+ `TaoMate-R1` LoRA（`4.7 GB`）：2×48 GB 上 25+25 层 2 段流水线（每卡 ~33 GB）；1×24/48 GB 上 50 层逐层 CPU Offload（仅 **3 步去噪**，速度极快！）；
  3. **阶段 3**：卸载 DiT 后单独加载 Video VAE + Audio VAE 解码出 `768p` MP4（126s/180s 沿用官方流式 `warm` bank 续生）。

### 模型 ③：`Vidu S3 Pro`（官方 `w4a8` 83 GB，29 层 MoE）
- **核心事实**：直接使用官方校准发布的 `avatar-pro/backbone/quantized`（`w4a8`, `83 GB`, 29 层 = **`2.86 GB`/层**）+ `refiner/avatar/quantized`（`16 GB`），在 `run_manifest.json` 填写 `"checkpoint_variant": "official_w4a8"`。
- **100% 无损两路跑法**：
  - **路 A（推荐 · 单卡 24/48 GB 逐层 CPU Offload + 多卡数据并行）**：
    - 要求宿主机/容器内存 ≥ 128 GB（或直接对 safetensors `mmap` 逐层读）；
    - 先 29 层逐层上卡跑完 `avatar-pro` DiT 将 latent 落盘 → 释放全部 DiT → 再单独加载 `16 GB` Refiner + `lightvae` 输出原生 `1080p` MP4；
    - 手里有 **8 张非同机散卡**时，直接把 100 条 F2F 按取模分给 8 张卡并行跑（8× 吞吐、0 跨机网络风险）！
  - **路 B（兜底 · 单机内存 < 100 GB 时走多机 TCP 流水线并行）**：
    - 29 层均分到 4 台 48 GB 卡（每台仅常驻 7–8 层 = **`21 GB`**），每步扩散经普通 TCP 依次传递单个 `[1, seq, 4096]` 隐藏态张量（仅 `~15–30 MB`/跳，普通网口 ~20–100 ms，无需 NVLink/RDMA）。
- **长视频（126s / 180s）**：完全沿用 `Vidu S3` 官方流式 chunk（0.50 s/chunk）连续生成，与我们已跑通的 `Vidu S3 Mini` 保持 100% 同一输入口径。

---

## 4. 必填 `run_manifest.json`（与 `capture_closed_api_template.py` 字段 100% 对齐）

> 请将 `--init-only` 生成的 `run_manifest.json` 中所有 `FILL_ME` 替换为真实值（否则 `verify_submission.py` 会直接报错拒收）：

- 顶层 `execution_mode`：`native_multi_gpu` / `block_cpu_offload_lossless` / `two_stage_pipeline_lossless` / `tcp_pipeline_parallel_lossless`
- `lossless_reproduction_attestation`：
  - `repo_url_and_commit_sha`：真实上游仓库与 commit SHA
  - `checkpoint_variant`：`official_bf16` 或 `official_w4a8`
  - `resolution_native`：`720p` / `768p` / `1080p`
  - `denoising_steps_official`：精确整数步数（如 `2`、`3`、官方默认整数）
  - `non_official_degradation`：必须为 `false`
  - `table2_native_vram_note`：如实记录原生单/双卡 OOM 下界或原生实测峰值

---

## 5. 一键验收与打包回传

```bash
# 1. 硬门控验收（--tier core 验 Core-30+5x126s+180s；--tier full 验 F2F-100+StreamEval-55+5x126s+180s）
python3 scripts/verify_submission.py \
  --submission-dir ./submissions/aptavatar_14b \
  --kit-dir ./eval_ws \
  --eval-scope open_heavy_lossless \
  --tier full

# 2. 通过后一键防密钥扫描打包回传
bash scripts/pack_submission.sh ./submissions/aptavatar_14b ./eval_ws open_heavy_lossless full
```
