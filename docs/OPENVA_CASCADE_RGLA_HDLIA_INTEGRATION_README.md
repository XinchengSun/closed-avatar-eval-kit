# OpenVA 全双工级联系统（ASR + VAD + LLM + TTS + DyStream）与 RGLA Listener / HD-LIA 接入总览

> **文档用途**：汇总 `ASR + VAD + LLM + TTS + DyStream` 单卡低显存实时级联版本的**最终代码仓库、精确分支/提交、底座与微调权重清单、逐行接入锚点（RGLA Listener `step_001500.pt` 与高清渲染器 `HD-LIA`）及单卡 RTX 4090 显存峰值实测数据**，供部署与二次集成工程师按单份文档一站式拉取和对接。
>
> **状态边界**：截至 `2026-12-25`，主级联低显存分支 [`codex/infra-release-20261111`](https://github.com/XinchengSun/OpenVA-Dialogue/tree/codex/infra-release-20261111)（PR #2）已包含 4 轮显存优化与优雅打断运行时，但**尚未默认合入** `RGLA step_001500.pt` 倾听门控与 `HD-LIA` 渲染权重覆盖。按本文第 2–3 节拉取并接入即可对齐完整目标版本。

---

## 一、仓库、分支与核心资产一站式拉取清单

### 1.1 代码仓库与分支对照（全部公开 GitHub）

| 用途 | 仓库与精确分支 / Commit | 包含内容 | 说明 |
| :--- | :--- | :--- | :--- |
| **实时级联主干（首选拉取）** | [XinchengSun/OpenVA-Dialogue](https://github.com/XinchengSun/OpenVA-Dialogue)<br>分支：[`codex/infra-release-20261111`](https://github.com/XinchengSun/OpenVA-Dialogue/tree/codex/infra-release-20261111)<br>Commit：`6c6d96629e`（[PR #2](https://github.com/XinchengSun/OpenVA-Dialogue/pull/2)） | CPU Paraformer 流式 ASR + Silero VAD + API LLM（分句早送）+ 本地官方 VoxCPM2 TTS + DyStream/LIA 25 FPS 渲染 + `server_mse.py` 优雅打断 + `inference_memory.py` 4 轮显存优化 + `configs/infra_20786.env.example` | 单卡消费级低显存级联最终版；尚未默认绑定 `step_001500` 与 `HD-LIA` |
| **RGLA Listener 权重与门控套件** | [Aent-8/Openva-Dialogue-GPT-Live (`research/listener/step1500/`)](https://github.com/Aent-8/Openva-Dialogue-GPT-Live/tree/main/research/listener/step1500)<br>同源镜像：[XinchengSun/closed-avatar-eval-kit (`ours_listener_lora1500/`)](https://github.com/XinchengSun/closed-avatar-eval-kit/tree/main/ours_listener_lora1500) | `weights/step_001500.pt`（`305,718 B`，rank-8 `audio_other_proj` 12,288 参数）、`openva1500/{adapter.py,inference.py}`、`patch_engine.py`、`verify.py` | 仅 `USER_SPEAKING` 启用、其余状态逐比特旁路；额外显存 `< 1 MiB` |
| **倾听侧因果麦克风稳压器（可选）** | [XinchengSun/closed-avatar-eval-kit (`scripts/adaptive_mic_leveler.py`)](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/scripts/adaptive_mic_leveler.py) | `SlowSpeechLinearLeveler`（v2.1 零前瞻因果稳压）与 v1 软压缩稳压，附[技术说明](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/docs/AUDIO_LEVELING_AND_ROBUSTNESS_NOTE.md) | 放于 VAD 下游、进入 `WrapedWav2Vec` 之前，防止过响/过轻麦克风导致动作偏移 |
| **HD-LIA 加载与双权重复现参考** | [XinchengSun/OpenVA-Dialogue (`main` · `research/listener/replay120/`)](https://github.com/XinchengSun/OpenVA-Dialogue/tree/main/research/listener/replay120)<br>Commit：`4801a52133` | [`replay.py`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/main/research/listener/replay120/replay.py)（含 `--lia-checkpoint` 严格 227 键加载与 `step_001500` 门控参考）、[`reference-20261206.json`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/main/research/listener/replay120/reference-20261206.json) | 离线 120s 双权重基准脚本，可直接复用其加载逻辑；`main` 未合入 PR #2 显存优化 |
| **GPT-Live 原生 S2S 对照仓（按需参考）** | [Aent-8/Openva-Dialogue-GPT-Live (`main`)](https://github.com/Aent-8/Openva-Dialogue-GPT-Live)<br>Commit：`519d81edbe` | GPT-Live 四态全双工 FSM + SmallWebRTC UDP 锁步 + MeanVC2 流式变声 + `dual_gpu_step1500.py` | 端到端语音模式参考仓，非级联 `ASR+LLM+TTS` 入口，不含 PR #2 显存压缩 |

### 1.2 底座与微调权重核验清单

| 资产名称 | 获取来源（公开链接 / 授权渠道） | 放置路径（相对 `OpenVA-Dialogue` 根目录） | 大小与 SHA-256 校验值 |
| :--- | :--- | :--- | :--- |
| **DyStream 动作底座** | [robinwitch/DyStream (`rev 9ad5b1d3`)](https://huggingface.co/robinwitch/DyStream/tree/9ad5b1d3b0ef7aece4b9855d972c1f819f04dfbb)（可用 `scripts/setup_weights.py` 拉取） | `checkpoints/last.ckpt` | SHA-256：`15baf05196834ca54b4da7c2c9fd372b572e650b1edd84cb5a92c4be1689f29b`（必须配合 `DYSTREAM_FOLD_EMA=1`） |
| **LIA 原版渲染底座** | 同上（`robinwitch/DyStream`） | `tools/pretrained_model/epoch=0-step=312000.ckpt` | SHA-256：`a9f06f55912dfa12ea18d77315f1c1675c5f67669097db8f155b4a4d75f9d31d` |
| **Wav2Vec2 音频编码器** | [facebook/wav2vec2-base-960h (`rev 22aad52d`)](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) | `tools/hf_models/wav2vec2-base-960h/` | `pytorch_model.bin` SHA-256：`c34f9827b034a1b9141dbf6f652f8a60eda61cdf5771c9e05bfa99033c92cd96` |
| **TorchVision VGG16** | [download.pytorch.org/models/vgg16-397923af.pth](https://download.pytorch.org/models/vgg16-397923af.pth) | `$TORCH_HOME/hub/checkpoints/vgg16-397923af.pth` | SHA-256 前缀：`397923af8e79cdbb...`（原 LIA 初始化 LPIPS 读取） |
| **官方 VoxCPM2 TTS** | 权重：[openbmb/VoxCPM2 (`rev 32279eff`)](https://huggingface.co/openbmb/VoxCPM2/tree/32279effe8c19989596f05d353d1447f51d9e915)<br>源码：[OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM) | `$FLASHAV2AV_DATA_ROOT/models/VoxCPM2` | 官方 BF16 完整运行环境（不支持仅安装 nano 版） |
| **RGLA Listener 微调权重** | [step_001500.pt (GitHub Raw)](https://github.com/XinchengSun/closed-avatar-eval-kit/raw/main/ours_listener_lora1500/weights/step_001500.pt) | `research/listener/step1500/weights/step_001500.pt` | `305,718 B`（12,288 参数）<br>SHA-256：`c6e9d2e7cc82ff84a419d78d0c7ae85d56adb2540f147de24e5ec44209afc466` |
| **高清渲染器 HD-LIA** | 受原版 LIA 再分发许可限制不放公开 GitHub；向项目维护者或授权项目存储获取原文件（训练数据见 [yangxiaoda/vividhead_hq](https://huggingface.co/datasets/yangxiaoda/vividhead_hq)） | 任意本地权重路径，启动时通过环境变量 `OPENVA_HD_LIA_CKPT` 传入 | `894,046,759 B`（仅覆盖 `face_generator` 227/227 键，结构完全同构）<br>• 主表版本 `step_120200.pt`：SHA-256 前缀 `3641fb5976569e87`<br>• `replay120` 归档版 `lia121600.pt`：SHA-256 `7cd9bd1f5bf537a646e024215c713d6221acbc4a110831364825d628379f9738` |

---

## 二、一站式拉取与目录组装命令

以下命令在 Linux / CUDA 目标机执行，拉齐全部代码、底座权重与 RGLA 套件并校验文件摘要：

```bash
# 1. 拉取单卡低显存级联最终分支（codex/infra-release-20261111 @ 6c6d96629e）
git clone -b codex/infra-release-20261111 --single-branch \
  https://github.com/XinchengSun/OpenVA-Dialogue.git OpenVA-Dialogue
cd OpenVA-Dialogue

# 2. 拉取 RGLA step_001500 门控套件与因果麦克风稳压器
git clone --depth 1 https://github.com/XinchengSun/closed-avatar-eval-kit.git /tmp/eval_kit
mkdir -p research/listener
cp -r /tmp/eval_kit/ours_listener_lora1500 research/listener/step1500
cp /tmp/eval_kit/scripts/adaptive_mic_leveler.py scripts/adaptive_mic_leveler.py

# 3. 下载 DyStream / 原版 LIA / Wav2Vec2 三项底座（需网络可访问 HuggingFace 或镜像）
python3 scripts/setup_weights.py --root "$PWD" \
  --model dystream-motion --model dystream-lia-renderer \
  --model wav2vec2-base-960h download

# 4. 校验关键底座与 RGLA 权重 SHA-256，并运行门控单测（验证说话/空闲旁路逐比特一致）
sha256sum checkpoints/last.ckpt \
  tools/pretrained_model/epoch=0-step=312000.ckpt \
  research/listener/step1500/weights/step_001500.pt
PYTHONPATH="$PWD/research/listener/step1500" python3 research/listener/step1500/verify.py
```

---

## 三、精确绑定指南：将 RGLA Listener 与 HD-LIA 接入 `codex/infra-release-20261111`

在拉取上述分支后，仅需按以下 3 处精确代码锚点完成绑定（均不改变 `inference_memory.py` 已有显存优化逻辑）：

### 3.1 绑定 RGLA Listener（`step_001500.pt`）

1. **加载并挂载适配器（必须在 CUDA Graph 捕获之前）**
   - 定位：[`dual_gpu_mic_realtime_ui_v8_playbuffer.py`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/dual_gpu_mic_realtime_ui_v8_playbuffer.py) **L66**（`app.load_dystream_model()` 之后）且位于 **L369**（`model.setup_cuda_graphs(...)` 之前）。
   - 前置要求：环境变量必须保持 `DYSTREAM_FOLD_EMA=1`（已在 `configs/infra_20786.env.example` 开启），且 `PYTHONPATH` 包含 `$PWD/research/listener/step1500`。
   - 接入代码（参照 [`openva1500/inference.py`](https://github.com/Aent-8/Openva-Dialogue-GPT-Live/blob/main/research/listener/step1500/openva1500/inference.py)）：
     ```python
     from openva1500.inference import install_loaded_app, role_call

     app.load_dystream_model()  # L66，需 DYSTREAM_FOLD_EMA=1
     if os.getenv("OPENVA_LISTENER_STEP1500", "1") == "1":
         install_loaded_app(app).to(app.DEVICE)
     ```
2. **逐帧按角色门控调用（保证说话态逐比特无损）**
   - 定位：`dual_gpu_mic_realtime_ui_v8_playbuffer.py` **L526–538**（`out1 = model.one_clip_only_inference_cuda_graph(...)`）。
   - 将直接调用替换为 `role_call(model, current_mode, ...)`（`current_mode == "USER_SPEAKING"` 时启用残差旁路，`ASSISTANT_ACTIVE` / `ASSISTANT_TAIL` / `IDLE_NO_USER` 时严格关闭并逐比特旁路原投影）。
   - 注意：切勿把适配器常开（Always-On）；常开会在回复段引入眼神/头姿偏移并抬高听期嘴部开度 P95（角色门控 `3.4%` vs 常开 `11.8%` vs 原版 `14.8%`）。
3. **打开 `server_mse.py` 的用户麦克风倾听路由（必看避坑）**
   - 定位：[`server_mse.py`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/server_mse.py) **L1620–1649** 与 **L2445–2491**、**L2854–2913**。
   - **关键约束**：[`configs/infra_20786.env.example`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/configs/infra_20786.env.example) 默认设置 `ENGINE_LISTENER_AUDIO=0`（此时不会把用户麦克风送入 `audio_other`，`current_mode` 也不会切到 `USER_SPEAKING`）。
   - 开启 `ENGINE_LISTENER_AUDIO=1` 时，`server_mse.py` L1637 硬性校验 `ENGINE_LISTENER_VIRTUAL_AUDIO` 非空（用于用户未说话时的虚拟倾听底音），否则启动直接抛 `RuntimeError`。
     - **零改代码启用法**：准备一段 2 秒 16 kHz 单声道纯静音 WAV（如 `ffmpeg -f lavfi -i anullsrc=r=16000:cl=mono -t 2 -c:a pcm_s16le silent_2s_16k.wav`），在 `.env` 中设置 `ENGINE_LISTENER_AUDIO=1` 与 `ENGINE_LISTENER_VIRTUAL_AUDIO=/path/to/silent_2s_16k.wav`。此时用户一开口即自动切 `mode="USER_SPEAKING"` 并触发 RGLA，用户静默时保持静音底噪不误动。
     - **推荐增强**：在 `server_mse.py` 的 `_pop_listener_other_hop()`（L2458）输出 `user_hop` 进入 `motion_worker` 前，串联 `scripts/adaptive_mic_leveler.py` 中的 `SlowSpeechLinearLeveler`（仅作用于动作侧 `audio_other`，不动 ASR/VAD 原始音频）。

### 3.2 绑定高清渲染器 HD-LIA（`step_120200.pt` / `lia121600.pt`）

- **定位**：[`app.py`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/app.py) **L159–195**（`load_visualization_model()`）。
- **关键顺序约束（必看）**：`app.py` 在 **L190–192** 调用 `cache_renderer_spectral_norm(torch, model.face_generator)` 将 eval 期谱归一化权重固定缓存。因此，**覆盖 `model.face_generator` 权重必须插在 L189（`model.eval().to(DEVICE)`）之前、L190 之后则会失效**（缓存会锁住旧版原 LIA 权重）。
- **精确插入代码**（放于 `app.py` L188 `model.load_state_dict(...)` 之后、L189 `model.eval().to(DEVICE)` 之前，参照 [`replay120/replay.py`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/main/research/listener/replay120/replay.py) L258–264）：
  ```python
  hd_lia_ckpt = os.getenv("OPENVA_HD_LIA_CKPT", "").strip()
  if hd_lia_ckpt:
      hd_state = torch.load(hd_lia_ckpt, map_location="cpu", weights_only=False)
      gen_sd = hd_state["generator"] if isinstance(hd_state, dict) and "generator" in hd_state else hd_state
      assert len(gen_sd) == 227, f"Unexpected HD-LIA generator keys: {len(gen_sd)}"
      model.face_generator.load_state_dict(gen_sd, strict=True)
      print(f"[Visualization] Loaded HD-LIA face_generator (227/227) from {hd_lia_ckpt}", flush=True)
  ```
- **开销与兼容性**：仅替换 `face_generator`（227 个张量结构与原版 100% 一致），`face_encoder`、`motion_encoder` 与 `flow_estimator` 沿用原 LIA；推理分辨率仍为 `512×512`，**额外显存 = `0 MB`，额外推理延迟 = `0 ms`**。

---

## 四、单卡配置与启动步骤

详细单卡环境安装见仓库文档 [`docs/single_gpu_4090.md`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/single_gpu_4090.md) 与 [`docs/infra_release_20261111.md`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/infra_release_20261111.md)。核心配置与启动顺序如下：

```bash
# 1. 生成单卡私有配置（CPU Paraformer + 远程 API LLM + 本地官方 VoxCPM2 + DyStream/LIA 同卡运行）
export FLASHAV2AV_DATA_ROOT=/data/openva-single-gpu
export PIPECAT_PYTHON=/path/to/pipecat/bin/python

"$PIPECAT_PYTHON" scripts/configure_custom_runtime.py \
  --runtime-root "$FLASHAV2AV_DATA_ROOT" \
  --source-env /path/to/private-base.env \
  --single-gpu 0 \
  --prompt-wav /path/to/reference.wav \
  --prompt-text-file /path/to/reference.txt \
  --pipecat-python "$PIPECAT_PYTHON" \
  --voxcpm-python /path/to/official-voxcpm/bin/python \
  --voxcpm-official-source /path/to/VoxCPM/src

# 2. 在生成的 custom_cascade.env 末尾追加 20786 低显存预设 + RGLA + HD-LIA 开关
cat <<'EOF' >> "$FLASHAV2AV_DATA_ROOT/config/custom_cascade.env"
source configs/infra_20786.env.example
export PYTHONPATH="$PWD/research/listener/step1500:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENVA_LISTENER_STEP1500=1
export OPENVA_HD_LIA_CKPT="/path/to/step_120200.pt"
export ENGINE_LISTENER_AUDIO=1
export ENGINE_LISTENER_VIRTUAL_AUDIO="/path/to/silent_2s_16k.wav"
EOF

# 3. 环境检查与启动
export ENV_FILE="$FLASHAV2AV_DATA_ROOT/config/custom_cascade.env"
bash scripts/flashav2av setup-single-gpu --check-only
bash scripts/run_demo.sh start
```

**启动后 3 项快速验收**：
1. 日志打印 `[Visualization] Loaded HD-LIA face_generator (227/227)` 且紧随其后打印 `[RENDER_MEMORY] spectral norm cache:`（确认加载顺序在缓存之前）。
2. 用户对着麦克风讲话时，日志出现 `mode=USER_SPEAKING`，数字人保持闭口并呈现自然微动/眨眼；切回回复态 `mode=ASSISTANT_ACTIVE` 时口型清晰，无眼神漂移。
3. 连续 3 轮对话与中途打断期间，通过 `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv -l 1` 记录服务进程并发显存峰值。

---

## 五、单卡 RTX 4090 显存峰值实测与分组件构成

### 5.1 整栈与纯渲染器峰值对照（实测来源：仓库文档与微基准）

| 测量口径与代码版本 | 硬件与设置 | 实测峰值显存 | 说明与验证边界 |
| :--- | :--- | :---: | :--- |
| **纯渲染器（`DyStream + RGLA step_001500 + HD-LIA step_120200`）** | 1×RTX 4090，`512×512 @ 25 FPS`，1-step + CUDA Graph | **`2.89 GB`**（`nvidia-smi`）<br>`2.18 GB` allocated / `2.79 GB` reserved | 暖首帧中位 `34.2 ms`（p95 `34.6 ms`），孤立 CUDA Graph 微基准 `29.63 FPS`（端到端稳态交付 `25.00 FPS`） |
| **单卡级联全栈优化前**<br>（[`codex/single-gpu-4090`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/single_gpu_validation_20260921.md)，2026-09-21） | 1×RTX 4090 (24 GiB)，CPU Paraformer + API LLM + 本地 VoxCPM2 + DyStream/LIA（stride=2，12.5 FPS） | **`13.01 GiB`**（`13,318–13,320 MiB`） | 90s 两轮、180s 持续运行与 100s 长故事整卡实测采样峰值 |
| **单卡级联全栈 4 轮优化后**<br>（[`codex/infra-release-20261111`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/infra_release_20261111.md)，2026-11-08 20786） | 1×RTX 4090，CPU Paraformer + Silero VAD + API LLM + 本地官方 VoxCPM2 + DyStream/LIA（全帧 `512×512 @ 25 FPS`） | **`10.27 GiB`**（`10,516 MiB`）<br>全链路实测区间 **`9.75–10.52 GB`**（论文口径 `9.79 GB` / `≤12 GB`） | 服务所属计算进程并发采样峰值；绑定 `RGLA + HD-LIA` 仅增 `< 1 MiB`。注：原文档明确标注**尚未在物理 12 GiB 显卡上完成全链路真机验收** |

### 5.2 分组件显存优化与权重清点明细

> 以下明细汇总自 [`docs/inference_memory_audit_20261028.md`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/inference_memory_audit_20261028.md) 与 [`docs/memory_round4_20261028.md`](https://github.com/XinchengSun/OpenVA-Dialogue/blob/codex/infra-release-20261111/docs/memory_round4_20261028.md)。各组件生命周期、分配池与 CUDA 上下文不同，**独立 allocated / reserved 数值不可直接线性相加**，仅用于定位大头与排查异常飙升。

| 组件 | 显存占用与优化项 | 实测 / 清点数值 |
| :--- | :--- | :--- |
| **DyStream 动作核心**（12 层 RoPE GPT + DiffusionHead） | CPU 侧一次性折叠 EMA（`DYSTREAM_FOLD_EMA=1`）+ 不参与 forward 的层留 CPU（省 `147.22 MiB`）+ 相同 RoPE/PE 位置表共享（省 `102 MiB`）+ 音频滑动窗口缓存 `8s→4s` | 稳态 `904.11 MiB` alloc / `1,066 MiB` reserved（优化前 `1,161.33 / 1,286 MiB`） |
| **LIA / HD-LIA 512×512 渲染器** | `DYSTREAM_CACHE_SPECTRAL_NORM=1` + `DYSTREAM_RELEASE_RENDER_INTERMEDIATES=1` + 参考图 `face_encoder` / `motion_encoder` 提取完卸载回 CPU | 真实训练权重子管线峰值 **`679.35 MiB`**（优化前 `807.10 MiB`）；叠加 `HD-LIA` 增量 **`0 MB`** |
| **本地官方 VoxCPM2 TTS（全栈最大头）** | AudioVAE 参考编码器缓存后卸载（省 `369.36 MiB`）+ 解码器固定权重复用（省 `173.39 MiB`）；另可选实验开关 `VOXCPM2_CPU_TEXT_EMBEDDING=1`（默认关，再省 `286.91 MiB`） | 权重清点：`base LM` `2.74 GiB` + `residual LM` `0.70 GiB` + 局部特征网 `0.78 GiB` + 两套 StaticKVCache `288 MiB`；AudioVAE 流式解码峰值 **`198.02 MiB`** alloc / `218 MiB` reserved（优化前 `864.65 MiB`） |
| **RGLA Listener (`step_001500.pt`)** | 仅 `audio_other_proj` rank-8 残差适配器（12,288 个 FP32 参数） | **`< 1 MiB`**（权重约 `48 KB`） |
| **ASR / 关键点 / LLM** | `Paraformer` 流式 ASR 运行于 CPU，`MediaPipe` 关键点强制 CPU 代理（禁 EGL），对话 LLM 走远程 API | **`0 MB`** GPU 显存 |
