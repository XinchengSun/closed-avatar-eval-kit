# 重型开源数字人模型首轮交付核验与返修说明

> **适用范围**：2026-12-23 交付的 3 份全量档（`eval_scope=open_heavy_lossless`，`tier=full`）重型开源模型归档包（共 483 条视频，合计约 25.31 GB，首轮上传仓库：[yangxiaoda/todelete-xincheng-bigmodel](https://huggingface.co/datasets/yangxiaoda/todelete-xincheng-bigmodel)）：
> - `aptavatar_14b_submission_20261223.tar`（15.57 GB，161 条）
> - `vidu_s3_pro_submission_20261223.tar`（2.44 GB，161 条）
> - `taomate_r1_submission_20261223.tar`（7.30 GB，161 条）
>
> **核验依据**：全量 483 条视频 `ffprobe` 容器/编码/码率/时长核验、`F2F-100` 逐条 `SyncNet`、`ArcFace`、头颈 ROI 客观锐度与自然统计指标（`Tenengrad` / `Laplacian` / `MSCN` 偏差）及 `WavLM/SenseVoice` 语音评测、`Listening 5×126s` 与 `Long-180s` 身份漂移和音画时长差核验、分任务抽帧色偏与高频噪声扫描、多任务视觉拼图人工复核、双盲 8 组主观评审（1–10 分制），以及三份上游仓库源码核对（[TaoLiveAIGC/AptAvatar](https://github.com/TaoLiveAIGC/AptAvatar)、[shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3)、[TaoLiveAIGC/TaoMate-H3](https://github.com/TaoLiveAIGC/TaoMate-H3)）。
>
> **公网直达入口（均无需内网权限，直接访问）**：
> - **在线图文版（GitHub 直接渲染，含 3 张实证拼图）**：https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/docs/HEAVY_MODELS_REWORK_20261225.md
> - **在线图文版（飞书公网只读链接）**：https://acnc6zeentra.feishu.cn/docx/JEs7d3pbRo88zcxp31qcxhXWnVb
> - **评测套件与门控脚本仓库**：https://github.com/XinchengSun/closed-avatar-eval-kit （[重型部署手册](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/docs/HEAVY_MODELS_LOSSLESS_DEPLOY_RUNBOOK.md) / [`verify_submission.py`](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/scripts/verify_submission.py) / [`pack_submission.sh`](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/scripts/pack_submission.sh)）
> - **三套上游代码与权重仓库**：[AptAvatar 代码](https://github.com/TaoLiveAIGC/AptAvatar) / [AptAvatar 权重](https://huggingface.co/TaoLiveAIGC/AptAvatar) / [中文 Wav2Vec2](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base) ｜ [Vidu-S3 代码](https://github.com/shengshu-ai/Vidu-S3) / [Vidu-S3 权重](https://huggingface.co/GensPI/Vidu-S3) ｜ [TaoMate-H3 代码](https://github.com/TaoLiveAIGC/TaoMate-H3) / [TaoMate-H3 权重](https://huggingface.co/TaoLiveAIGC/TaoMate-H3)

---

## 一、核验结论与留用/返修边界

三份提交包均通过了基础 `verify_submission.py` 硬门控（`hard_gate_passed: true`），但该脚本仅检查文件完整度、音轨封装与黑屏/死帧，未覆盖高频噪声崩塌与局部色偏畸变。结合客观指标、同系列基线对照与人工抽帧核验，三套模型的处置边界如下：

| 模型 (`system_id` 与首轮提交版本) | 条数 / 体积 | 核验结论 | 直接留用范围 | 返修范围与优先级 |
| :--- | :---: | :--- | :--- | :--- |
| **`aptavatar_14b`**<br>(`AptAvatar@c3cc19ca4481`) | 161 / 15.57 GB | **整包不可用，须排查后全量重跑** | 无（0/161 留用） | **P0 必改**：全量 161 条（第 0 帧后画面崩塌为棕褐色棋盘格噪声） |
| **`vidu_s3_pro`**<br>(`Vidu-S3@c03189aacaf4`) | 161 / 2.44 GB | **画质与色偏系统性退化，暂不入表，须对照验证后重跑** | 无（A/B 定位根因后重跑全量 161 条） | **P0 必改**：消除面部荧光品红/蓝紫色斑、边缘荧光条带与锐度下降；去右下角水印并统一高码率写出；修正分辨率声明 |
| **`taomate_r1`**<br>(`TaoMate-H3@abe6ddd6a83f`) | 161 / 7.30 GB | **主体画质与同步达标，优先留用；仅做 4 条提示词/时长对照小测** | `listening_5x126s` (5)、`long_180s` (1) 直接留用；`streameval_human55` (55) 与 `f2f_100` (100) 视小测结果决定是否增量优化 | **P1 建议对照**：按官方 `ref2av_prompt.txt` 格式与精确时长先测 4 条样本，核实复读型 `WER` 是否可显著改善；修正 `run_manifest.json` 2 处字段笔误 |

> **公平入表原则**：在返修通过前，本轮受损的 `vidu_s3_pro` 质量指标（含主表、长时稳定性表与客观锐度/动态表）与 `aptavatar_14b` 均暂缓入表，避免因推理算子或环境异常对重型开源模型形成失真低分。

---

## 二、返修前准备与防踩坑规范

1. **备份首轮目录，在干净目录执行重跑**：全量重跑 `aptavatar_14b` 与 `vidu_s3_pro` 前，请先移走首轮目录（如 `mv submissions/vidu_s3_pro submissions/vidu_s3_pro_r1_bak`），避免旧视频或 `f2f_100/telemetry.jsonl` 追加残留污染新结果。`taomate_r1` 的 4 条对照小测请使用独立临时输出目录（`taomate_h3.ref2av` 在目标目录已存在 `video.mp4` 时会直接报错退出）。
2. **`run_manifest.json` 禁止出现 `" | "` 字符**：`verify_submission.py` 的占位符检查会拦截任何包含 `" | "`（空格-竖线-空格）的字段值。更新 `resolution_native`、`checkpoint_variant` 或 `table2_native_vram_note` 时，请使用 `/` 或 `;` 分隔，不要使用 `" | "`。
3. **补录热态推理耗时以对齐速度口径**：首轮三份 `f2f_100/telemetry.jsonl` 的 `wall_s` 均含模型加载时间（`wall includes model load`），会明显拉低重型模型在跨硬件速度表中的 `Model FPS`。重跑 `aptavatar_14b` 与 `vidu_s3_pro` 时，请在保留 `wall_s` 的同时补充记录扣除首次加载后的纯推理耗时字段 `infer_s`（以及对应纯推理帧率），便于与其余开源基线的热态 `Model FPS` 同口径对比。

---

## 三、分模型问题定位、源码核对与返修方案

### 3.1 [P0 必改] `AptAvatar 14B`（`aptavatar_14b`，全量 161 条）

#### 1. 实测故障现象
- **首帧正常、后续帧全面崩塌**：分层抽检 4 类任务共 37 条视频（20 条 `F2F`、10 条 `StreamEval`、5 条 `Listening`、1 条 `180s` 与 1 条短样例），全部 `37/37` 条第 `0` 帧均为清晰原始参考图（`F2F001`、`F2F002` 的 `ArcFace` 仅在单帧检出人脸，得分 `0.9268`，`num_frames_scored = 1`）；其中 `31/37` 条在第 `1` 帧即崩塌为高频率棕褐色编织状棋盘格噪声，`Listening p1–p5` 前 2 帧略平滑随后同样全屏退化为棕褐噪声，仅在说话末段偶现极淡轮廓。
- **核心指标失效与异常码率**：`SyncNet` 对 `F2F001`/`F2F002` 均报 `no_face`；双盲 8 组主观评审（`F2F001/004/007` 与 `p1–p5`，1–10 分制）全员评分为最低分 `1.0 / 1.0`；受全帧高频随机噪声难以压缩影响，全量 `161/161` 条视频码率异常升高至 `12.4–51.2 Mbps`（`F2F-100` 全部 100 条均在 `37.4–47.5 Mbps`，无一条低于 `10 Mbps`），单包体积膨胀至 `15.57 GB`。
- **推理速度异常线索**：首轮 `telemetry.jsonl` 显示单条 `F2F001`（23.37 s）耗时 `526.3 s`（中位 `438.2 s`，约 `1.09 FPS`，最长 `982.4 s`），在 `L20D`（275 GB，`sm_103`）硬件上对 2-NFE 模型显著偏慢，提示推理路径可能存在非预期步数、重复编译或算子回退。

**视觉抽帧实证图（公网直链）**：[查看原图（GitHub）](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/media/audit_heavy3_20261225/sheet_aptavatar.jpg) ｜ [Raw 原图](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_aptavatar.jpg)

![AptAvatar 14B 视觉抽帧核验：第 0 帧清晰，第 1 帧起全面崩塌为棕褐色高频棋盘格噪声](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_aptavatar.jpg)

#### 2. 源码级根因排查顺序
核对 [TaoLiveAIGC/AptAvatar](https://github.com/TaoLiveAIGC/AptAvatar) 源码（`AptAvatar/src/pipeline/AptAvatar_pipeline.py` L345、L372、L389–390）：每步去噪后代码将参考图 VAE 潜变量 `self.latent_motion_frames` 直接覆写回 `latent[:, :1]`（故第 0 帧必然清晰），随后 `match_and_blend_colors_torch(..., color_correction_strength=1.0)` 将未去噪的高斯噪声按参考图色温偏色，形成肉眼所见的棕褐色噪声。这说明 VAE 编解码与后处理已执行，故障位于 **DiT 去噪前向或权重/步数配置**。请按以下顺序定位：

1. **先跑官方自带单卡样例做隔离**：
   - 将 `AptAvatar/src/pipeline/AptAvatar_pipeline.py` L22–23 的 `COMPILE_MODEL = True` 与 `COMPILE_VAE = True` 先改为 `False`（排除 Inductor/Triton 在 `sm_103` 上编译期异常及单卡复编译耗时），运行官方原生脚本 `bash inference_script_single_gpu.sh`（使用仓库自带 `examples/woman.png` + `woman.wav` + `woman_template.txt`），先区分是基础运行环境故障还是评测批跑脚本故障。
2. **核查注意力后端与 `flash_attn_3` / `xformers` 冲突（首要嫌疑）**：
   - `AptAvatar/wan/modules/attention.py` 在 `FLASH_ATTN_3_AVAILABLE` 为真时会优先调用 Hopper `sm_90` 专用的 `flash_attn_interface.flash_attn_varlen_func`，且官方 `README.md` 明确指出若环境安装了 `flash_attn_3`，会与 `xformers` 内置 FA3 内核冲突，须执行 `pip uninstall flash_attn_3`。
   - 检查 `pip list | grep -iE "torch|flash|xformers|triton"`；先卸载 `flash_attn_3`，再于单条测试中将 `wan/modules/attention.py` 的 `FLASH_ATTN_2_AVAILABLE` 与 `FLASH_ATTN_3_AVAILABLE` 临时置为 `False`，强制走 PyTorch 原生 `F.scaled_dot_product_attention` 验证画面是否恢复正常。
   - **生产批跑注意事项**：`wan/modules/attention.py` 源码注明该 SDPA 回退路径会忽略 `q_lens`/`k_lens` 填充掩码，故 SDPA 仅建议用于单条定位；确认故障源于旧版预编译 FlashAttention 轮子后，全量 161 条建议改用适配当前 CUDA/`sm_103` 架构编译的 `flash_attn`（或在 SDPA 分支补齐 `attn_mask` 后再跑全量）。
3. **核对 2-NFE 蒸馏权重、步数日志与音频编码器**：
   - 检查日志中 `WanModel.from_pretrained` 是否出现 missing/unexpected keys，确认加载的是 [TaoLiveAIGC/AptAvatar](https://huggingface.co/TaoLiveAIGC/AptAvatar) 2-NFE 蒸馏版完整权重（未混入未蒸馏的 40 步 `Wan2.1-I2V-14B` 底模；未蒸馏底模在 2 步无 CFG 下会直接输出未去噪噪声）；
   - 检查单步耗时日志 `[generate] model denoise per step: ...s`（`AptAvatar_pipeline.py` L361），核实 `AptAvatar/configs/infer_params.yaml` 保持 `sample_steps: 2`、`sample_shift: 5`、`frame_num: 73`、`motion_frames_num: 9`、`height: 1280`、`width: 704`，未开启 `--use_cfg`，且 `--wav2vec_dir` 指向 [TencentGameMate/chinese-wav2vec2-base](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base)。

#### 3. 放行全量前双样例门控（必做）
启动全量 161 条前，须先单跑通过 **1 条说话样例（`F2F001.mp4`）+ 1 条纯静音倾听样例（`p1.mp4` 前 20 秒，验证 `inference.py` L77 `loudness_norm` 在纯静音输入下无 NaN 或噪声放大）**：
- 目视抽帧核对 `F2F001.mp4`（`t = 0.0 / 1.0 / 5.0 / 15.0 s`）与 `p1.mp4`（`t = 0.0 / 5.0 / 15.0 s`）全程人脸清晰自然，无棋盘格噪声；
- 实测视频码率回落至正常自然视频区间（约 `2–12 Mbps`，须 `< 15 Mbps`）；
- `F2F001.mp4` 中段与尾段均能正常检出人脸（非仅第 0 帧检出）。

---

### 3.2 [P0 必改] `Vidu S3-Avatar Pro`（`vidu_s3_pro`，全量 161 条）

#### 1. 实测异常与同系列 `Vidu S3-Mini` 对照
本轮交付的 `Vidu S3-Pro`（133B MoE + 13B Refiner）与同底图、同原生分辨率（`768×1376 @ 24 fps`）的 `Vidu S3-Mini`（19B Dense INT8 + 13B Refiner，单卡 RTX 4090）对照，存在显著的画质退化与局部色偏污染：

| 对比维度 | `Vidu S3-Pro`（本轮交付） | `Vidu S3-Mini`（4090 参照） | 异常说明 |
| :--- | :---: | :---: | :--- |
| `F2F-100` 双盲清晰度（1–10 分制，`F2F001/004/007`） | `5.20`（`4.5 / 6.6 / 4.5`） | `8.57` | 低 `3.37` 分；裁判指出面部荧光品红-蓝紫色斑、唇齿糊化与边缘形变块 |
| `F2F-100` 全量头颈锐度（`Tenengrad` / `Laplacian`） | `3353.8` / `1343.6` | `4164.8` / `1830.9` | 客观锐度下降 `19.5%–26.6%` |
| `F2F-100` 全量自然统计畸变（`MSCN Dev` $\downarrow$） | `0.3145` | `0.0406` | 统计畸变放大 `7.7` 倍 |
| `F2F-100` 人脸身份一致（`Face ID`） | `0.748`（`0.701–0.777`） | `0.845` | 低 `0.097` |
| `F2F-100` 抽帧品红霓虹色斑命中（每条抽 3 帧，阈值 `>0.1%` 像素面积） | **`6/27` 条（22.2%）** | `0/12` 条（0%） | `F2F009 (1.25%)`、`F2F037 (0.64%)`、`F2F005 (0.51%)`、`F2F041 (0.33%)`、`F2F007 (0.29%)`、`F2F001 (0.12%)` 面部/前景出现荧光品红-蓝紫色斑 |
| `Listening 5×126s` 霓虹光斑与额头金属方斑（每条抽 3 帧，青色 `>0.5%`） | **`5/5` 条（100%）**；相邻采样帧背景角块 L1 差中位数 `25.6–50.5` | `0/5` 条（0% 荧光青/品红） | `Pro` 画面两侧出现高饱和绿/金/青闪烁网格墙且 `p3` 额头现金属方斑（双盲稳定性 `2.58`）；注：`Mini` 在 126 s 纯静音下亦存在非霓虹类语义背景漂移（双盲稳定性 `2.22`） |
| `Long-180s` 身份漂移与左右边缘荧光条带 | `ΔFace ID = -0.0572`；`t=160s` 青色异常 `7.59%`，背景差 `51.10` | `ΔFace ID = -0.0147` | `Pro` 在 `t=160s` 左右边界出现贯穿整幅的对称蓝绿荧光竖条，漂移为 `Mini` 的 `3.8` 倍 |
| 右下角水印与编码参数 | 全量带 `AI-generated` 水印（`-crf 18`） | 无水印（`quality=8`） | 叠加压缩软化并暴露双盲来源 |

> **正面与边界确认**：① `Vidu S3-Pro` 口型同步（`Sync-C = 6.76`、`Sync-D = 8.37`）优于 `Mini`（`6.14 / 9.25`），且主动聆听 `5/5` 条闭口（`false_open = 0.00 s`，优于 `Mini` 的 `37.21 s`）；`StreamEval-55` 短片段（中位 `5.04 s`）抽检 `0/14` 命中品红色斑、锐度较高（`lap_med = 356.3`），说明色偏与条带故障随长时自回归演化显著放大。② `F2F-100` 中 `57/100` 条 `AV_offset = +1` 源于官方 `validate_transformers.py` L359 的 1 帧音频前置填充（`mux_audio_lead_frames = 1`），`SyncNet` 会自动搜索偏移，不构成故障，无需改动。

**视觉抽帧实证图（公网直链）**：[查看原图（GitHub）](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/media/audit_heavy3_20261225/sheet_vidu_pro.jpg) ｜ [Raw 原图](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_vidu_pro.jpg)

![Vidu S3-Pro 视觉抽帧核验：F2F 品红荧光色斑与水印、Listening 霓虹网格墙与额头金属方斑、Long-180s 左右对称荧光竖条](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_vidu_pro.jpg)

#### 2. 源码级根因分析与分级 A/B 验证方案（先零下载验证，再决定是否切 BF16）
核对 [shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) 源码确认：
1. **水印与 `-crf 18` 压缩来源已由源码确认**：`Vidu-S3/engine/apps/media.py`（L113）的 `save_video()` 硬编码了 `ffmpeg_params=["-vf", watermark_filter(width), "-crf", "18"]`（`engine/runtime/encoder.py` L13–18 叠加 `AI-generated` 水印）。
2. **分辨率口径对齐（非协作者配置错误）**：`configs/engine/avatar_infer.yaml` 与 `engine/apps/media.py`（L20–44）确认官方 Avatar 默认预设为 `--resolution 512`（经 2× Refiner 后输出 `768×1376` / `1024×1024` / `1376×768`，属 768p 面积档，与 `Vidu S3-Mini` 一致；`media.py` 中 `"1080p"` 对应 `1440` 预设，并非 Avatar 默认档）。首轮 `run_manifest.json` 写 `"1080p"` 系沿用前期部署手册简称，返修时保持官方 `--resolution 512` 并将清单字段据实更新为 `768p (768x1376 / 1024x1024 / 1376x768, backbone=512 + 2x refiner)` 即可。
3. **色斑、对称竖条与锐度下降的 3 个待验技术路径**：相比单卡 4090 上表现正常的 `Vidu S3-Mini`（SDPA 注意力 + 单卡 `cp_group=None` + `sm_89`），本轮 `Vidu S3-Pro` 同时存在三处变量：① `engine/transformer/modules/attention.py`（L23–28）在 `sm_100/sm_103` 上分发至 `flash_attn_func`；② `w4a8` 主干（`triton_ops/w4a8.py`、`moe.py`）与 `int8` Refiner（`triton_ops/int8.py`）均执行自定义 Triton `tl.dot(int8, int8, out_dtype=tl.int32)`；③ 4 卡并行路径（主干 `tp_group` + Refiner `cp_group` 及 `dense_refiner.py` L87 `quantized_cp_rank`，`Pro 180s` 画面左右对称竖条高度契合空间切分或量化通道溢出特征）。

**请按算力与下载成本从低到高，仅用 2 条短样本（`F2F001` 前 10 秒 + `p1` 前 20 秒）完成三级 A/B 定位后再放全量**：

- **通用前置修改（全部测试均应用）**：
  1. 在 `engine/apps/media.py` L113 去掉水印并提高编码质量：将 `ffmpeg_params=["-vf", watermark_filter(width), "-crf", "18"]` 改为 `ffmpeg_params=["-crf", "12", "-bf", "0"]`（与 `Vidu S3-Mini` 无水印高码率封装对齐）。
  2. 显式传入固定中性英文提示词（核查首轮实际传入的 `--prompt`，排除空提示词或环境词诱发霓虹灯效）：
     - 说话任务：`"A medium close-up portrait of the person speaking warmly and naturally to the camera with subtle head nods, steady studio background, balanced lighting, no visual effects."`
     - 聆听任务：`"A calm portrait of the person sitting still facing the camera, listening attentively with natural eye blinking and relaxed closed lips, static plain studio background, steady camera, no background lighting effects."`
- **阶段 A0（零权重下载，约 1 分钟，排查 `sm_103` `flash_attn_func` 与 Prompt）**：
  - 保持现有 4 卡 `w4a8 + int8` 权重，临时将 `engine/transformer/modules/attention.py` L23–28（`capability in ((10, 0), (10, 3))`）替换为 PyTorch 原生 `F.scaled_dot_product_attention` 后复测 2 条短样本。若荧光品红/青色斑与竖条立即消失且锐度恢复，则无需下载 BF16 权重，直接以 SDPA 修复方案重跑全量 161 条。（注：`validate_transformers.py` L457 硬校验 `world_size == 4`，因此该脚本不可直接传 `--nproc_per_node=1`；如需进一步隔离 4 卡 `tp_group`/`cp_group`，须在独立脚本中以 `tp_group=None, cp_group=None` 调用 `build_vidu_s3_model`。）
- **阶段 A1（仅下载约 26 GB Refiner BF16，排查 `int8` Refiner）**：
  - 若阶段 A0 仍存在色斑/模糊，从 [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) 拉取 `refiner/avatar/bf16/`，直接调用 `validate_transformers.py`（注意 `offline_inference.py` 不接收 `--*-gemm-backend` 且硬编码 `quantized/` 路径，必须直接调用 `validate_transformers`）：
    ```bash
    torchrun --standalone --nproc_per_node=4 -m engine.apps.validate_transformers \
      --task avatar --variant pro --model-root <MODEL_ROOT> \
      --backbone <MODEL_ROOT>/avatar-pro/backbone/quantized --backbone-gemm-backend w4a8 \
      --refiner  <MODEL_ROOT>/refiner/avatar/bf16          --refiner-gemm-backend  bf16 \
      --text-encoder <TE_DIR> --video-vae <VAE_PTH> --wav2vec <W2V_DIR> \
      --resolution 512 --seed 42 --duration 10 --image portrait_main.png --audio F2F001.wav \
      --prompt "<SPEAKING_PROMPT>" --output ./ab_a1_F2F001.mp4
    ```
- **阶段 A2（全 BF16 对照，约 248 GB 主干 + 26 GB Refiner，排除 `w4a8` MoE 量化算子）**：
  - 若阶段 A1 仍出现面部荧光品红斑或对称边缘彩条，再拉取 `avatar-pro/backbone/bf16/`（4 卡分摊每卡约 `62 GB`，远低于 `L20D` 单卡 `275 GB` 上限），将上条命令改为 `--backbone <MODEL_ROOT>/avatar-pro/backbone/bf16 --backbone-gemm-backend bf16`。
  - 一旦任一阶段消除荧光色斑与对称彩条并恢复锐度，即锁定该配置重跑全量 161 条（同步按实际权重更新 `run_manifest.json` 的 `checkpoint_variant` 与备注）。若全 BF16 + SDPA 下仍复现相同色斑/竖条，请暂停批跑并将 `validate_transformers.py` 输出的 `tensors` 统计 JSON 与 2 条短样本回传联合定位。

#### 3. 放行全量前单条验收阈值
- `F2F001.mp4` 全程（重点检查 `t = 2.0–4.0 s` 及中后段）无任何荧光品红/蓝紫色斑、前景灰绿污块或边缘竖条光带，右下角无 `AI-generated` 水印，人脸与发丝锐度不低于 `Vidu S3-Mini`；
- `p1.mp4`（前 20 秒及后续 126 秒试跑）消除高饱和绿/金/青闪烁网格墙与额头金属方斑（说明：纯静音超长序列下的轻微非霓虹类语义背景偏移在 `Vidu S3-Mini` 中亦存在，可能属模型架构固有特性；如在全 BF16 下仍偶发轻微非霓虹背景渐变，如实记录即可，不阻塞全量交付）。

---

### 3.3 [P1 局部对照，主体留用] `TaoMate-R1 / MiniMax-H3`（`taomate_r1`）

#### 1. 已验收达标项（直接留用，不重跑）
- **画质与口型同步表现优异**：`F2F-100` 的 `Tenengrad` 客观锐度（`5356.9`）居全部开源模型第 1，`Laplacian` 锐度（`2234.4`）居生成式/DiT 开源基线第 1（总榜第 2，仅次于 `LiveTalking` `2872.9`）；双盲清晰度 `8.70`（`F2F007` 获双盲第 1 名 `9.5 / 9.4`）；`Sync-C = 7.39`、`Sync-D = 8.30`，全部 `100/100` 条 `AV_offset = 0.0`；全任务抽帧均无色偏、无水印、无崩塌。
- **聆听与长视频干净稳定**：`Listening 5×126s` 全部 `5/5` 条零误张嘴（`false_open = 0.00 s`）、双盲稳定性均值 `8.76`（`p2` 综合评分 `8.4`、稳定性 `9.3`，获双盲第 1 名）、音轨正确封装 `listen_user_126s_16k.wav`（`-26.1 / -1.6 dB`）；`Long-180s` 画面全程锐利连贯。
- **身份分属基座固有分布**：`F2F-100 Face ID = 0.657`（`0.623–0.682`）与同源 MiniMax-H3 基座的 `SenseNova-Realita RefA2V`（`0.669`）/ `RefA2VA`（`0.633`）一致，视觉复核本人特征吻合，不属推理故障。

**视觉抽帧实证图（公网直链）**：[查看原图（GitHub）](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/media/audit_heavy3_20261225/sheet_taomate.jpg) ｜ [Raw 原图](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_taomate.jpg)

![TaoMate-R1 视觉抽帧核验：F2F / Listening / Long-180s 清晰锐利、无色偏无水印、Listening 保持自然闭口](https://raw.githubusercontent.com/XinchengSun/closed-avatar-eval-kit/main/media/audit_heavy3_20261225/sheet_taomate.jpg)

#### 2. `F2F-100 WER = 34.24%` 根因与 4 条最小成本对照（勿盲目重跑全量）
- **客观现象与责任边界说明**：
  - 逐条复核全部 97 条有效非打断题 ASR 结果证实，高 `WER` 并非内容截断（`hyp_len / ref_len` 均值 `1.095`，无一条低于 `0.75`，有 `31/97` 条超过 `1.15`），而主要是**跨块复读与撞词**：
    1. 短句组（`<=70 字`，n=34）均值 `WER` 达 `38.5%`，反高于中等句组（`71–120 字`，n=46，均值 `27.5%`）。例如 `F2F076`（46 字）将中间句复读 2 遍（`WER 58.7%`）；`F2F087`（64 字）将末句复读 4 遍（`70.3%`）；`F2F090`（62 字）复读串词（`75.8%`）；双盲样例 `F2F004`（113 字）亦出现扩写复读（`WER 31.9%`）且头部基本静止（双盲自然度 `5.3`）。
    2. 超长组（`>170 字`，n=4）均值 `WER` 升至 `73.6%`，这与 `TaoMate-H3/src/taomate_h3/ref2av/streaming.py` 中 `CleanHistoryAttention` 仅保留**首块视频 sink（不含首块音频）+ 最近 2 个 34 帧音视频块（约 `2.83 s`）**的 KV 窗口上限一致。
  - **两项可改善的驱动口径因素（注：首轮自由格式提示词源于我方初版部署手册，非执行失误）**：
    1. **官方 Ref2AV 提示词模板差异**：`TaoMate-H3/examples/ref2av_prompt.txt` 与 `conditioning.py`（L107 自动注入 `<Picture 1>: `）要求显式使用 `<Picture 1>` 绑定人像、用 `Speech Attribution: Speaker_1 says: <d>[Chinese] ... </d>` 包裹台词，并附带 `Sound-Visual Alignment` 防复读条款。
    2. **多余尾时长填充诱发复读**：核查 `digitalhuman_h3/model/geometry.py`（`align_frame_count` / `native_frames_for_duration`）确认，`taomate_h3.ref2av` 的原生时间粒度为 **`17*n + 5` 帧 @ 24 fps（约 `0.71 s` 步长）**，支持任意正浮点数 `--duration`（5 秒整倍限制仅属 README 中的 T2AV/FL2AV 章节）。首轮封装脚本将 `--duration` 向上取整至 5 秒倍数，导致 `F2F-100` 普遍多出 `+0.19 s` 至 `+5.21 s` 空余尾时长（`StreamEval-55` 亦有 `25/55` 条超出原刺激 `>3 s`，如 `1.04 s -> 5.17 s`），直接促使模型在念完台词后重复念句填满剩余时长。
- **4 条对照小测方案（推荐在独立临时目录执行，耗时仅约 20 分钟）**：
  - 请先核实首轮实际发送的 prompt 模板与 `--duration` 传入值；若首轮未采用 `<d>[Chinese]...</d>` 防复读模板或按 5 秒取整了时长，请仅对 **`F2F004`、`F2F076`、`F2F087`、`F2F090`** 这 4 条样本，传入**精确浮点原音频时长 `--duration <exact_wav_dur_s>`** 并采用下方精简官方模板复测并试听：
    ```text
    subject_definitions:
    <Subject 1> is Speaker_1, the adult person in <Picture 1>.
    <Picture 1> defines the presenter's identity, clothing, background and lighting.
    Summary: The exact same person from <Picture 1> speaks naturally to the camera in one uninterrupted video.
    Narration 1: Vertical 9:16 portrait composition, static eye-level camera, preserve <Picture 1>'s framing, background and lighting. Natural head motion, eye blinking and expressive facial micro-expressions. No captions, subtitles or watermarks.
    Speech Attribution:
    Speaker_1 says: <d>[Chinese] {full_text}</d>
    Sound-Visual Alignment: Clear dry Mandarin speech with no music or background noise. Only the quoted dialogue in this video is spoken, exactly once, at a natural measured pace. Do not repeat the dialogue, add greetings or filler, or restart speech to fill time. If the line finishes early, hold a natural quiet expression until the video ends.
    ```
  - **决策分支**：
    - 若 4 条试听确认复读现象明显消除（尤其是 `F2F076/087/090` 不再重复念句、`F2F004` 语流与头部自然度改善），建议**仅重跑 `f2f_100/`（100 条）**（注意 `F2F092` 为纯英文题，台词标签改用 `<d>[English] ... </d>`，语种说明改为 `English`）；其余 `listening_5x126s/`、`streameval_human55/` 与 `long_180s/` 均可直接留用（如时间充裕，也可顺带用精确 `--duration` 补跑 `streameval_human55/` 中超出 `>3 s` 的条目，非强制）；
    - 若 4 条改用官方模板与精确时长后复读无明显改善，则证实 `34.24%` 确系模型在多轮长文本与短 KV 窗下的固有能力边界，**整包 161 条全部直接留用，无需重跑**。
- **元数据笔误修正（2 处字段，无需重跑视频）**：`taomate_r1/run_manifest.json` 中 **`taomate_streameval_speaking_prompt_note`** 与 **`streameval_speaking_prompt_note`** 两项均误写了 `StreamEval` 30 条倾听题混入了 `listen_user_126s_16k.wav`。抽测 `sa_v1_021/024/027_digital_human.mp4` 音频电平为 `-53.1` 至 `-55.5 dB`（近静音底噪，符合 `StreamEval` 静音倾听口径），更正这两处文字描述即可。

---

## 四、统一门控验收与增量回传规范

完成第 3 节对应分模型的单条门控与批跑后，按以下 4 步完成最终打包：

1. **逐任务抽帧复核**：在完整目录下，对重跑模型抽检 `f2f_100/F2F001.mp4`、`F2F007.mp4`、`listening_5x126s/p1.mp4` 与 `p4.mp4`、`long_180s/long_180s_zh.mp4` 及 `streameval_human55/` 任意 2 条，确认视觉、水印、码率与音轨均达第 3 节对应阈值。
2. **合并后跑整包硬门控**：
   - 全量重跑包（`aptavatar_14b`、`vidu_s3_pro`）可直接执行套件一键验收打包脚本（自动完成硬门控、密钥扫描、无压缩 `tar -cf` 与 `.sha256` 生成）：
     ```bash
     bash scripts/pack_submission.sh ./submissions/<system_id> ./eval_ws open_heavy_lossless full
     ```
   - 局部增量补丁（若 `taomate_r1` 重跑了 `f2f_100/`）：须先将新 `f2f_100/`（含新 `telemetry.jsonl`）替换进本地完整的 `submissions/taomate_r1/` 目录，更新 `run_manifest.json`（核实无 `" | "`），对**合并后的完整目录**运行：
     ```bash
     python3 scripts/verify_submission.py \
       --submission-dir ./submissions/taomate_r1 \
       --kit-dir ./eval_ws \
       --eval-scope open_heavy_lossless \
       --tier full
     ```
     确认 `hard_gate_passed: true` 后，仅将更新后的 `f2f_100/`、`run_manifest.json` 与 `GATE_REPORT.json` 打为增量包 `taomate_r1_f2f100_patch_<YYYYMMDD>.tar`（附 `.sha256`）回传，无需重传已留用子目录。
3. **仅改清单情况**：若 `taomate_r1` 4 条对照决定整包留用，仅回传修正 2 处描述笔误后的 `taomate_r1/run_manifest.json` 即可。
4. **交付物清单与回传渠道**：
   - 必传：`aptavatar_14b_submission_<YYYYMMDD>.tar`、`vidu_s3_pro_submission_<YYYYMMDD>.tar` 及对应 `SHA256SUMS_DELIVERY.txt`；
   - 选传：`taomate_r1_f2f100_patch_<YYYYMMDD>.tar`（或更新版 `taomate_r1/run_manifest.json`）；
   - 回传渠道：沿用首轮大文件传输仓库（[yangxiaoda/todelete-xincheng-bigmodel](https://huggingface.co/datasets/yangxiaoda/todelete-xincheng-bigmodel)）或团队约定网盘，同步发送 `.sha256` 核对；校验与打包脚本统一从公开仓库 [XinchengSun/closed-avatar-eval-kit](https://github.com/XinchengSun/closed-avatar-eval-kit) 拉取。

---

## 五、评测接收侧同步修正的论文入表口径（透明备忘）

以下 4 项均在评测接收侧与论文草稿端同步完成修正，无需协作者额外操作，在此统一披露以保证各模型严格同口径公平对比：

1. **`TaoMate-R1` 的 `Voice ID` 评分口径**：`TaoMate-R1 (Ref2AV)` 无外部参考音频输入，首轮脚本将其生成语音与外部 `ref_voice_zh_5s_24k.wav` 对比得到 `0.879` 属评测脚本口径偏差。同时，为避免将「句内音色自一致性」（`TaoMate-R1 = 0.933`）与「相对目标参考音频相似度」（`Ours = 0.921`、`Realita RefA2VA = 0.913`）混排在同一列造成跨口径误比（在同口径句内自一致性上，`Realita RefA2VA = 0.945`、`Ours = 0.943`、`TaoMate-R1 = 0.933`），表 1 `Voice ID` 列将严格锁定为「相对参考音频相似度」，`TaoMate-R1` 标为 `N/A*`，并在表注中统一披露全部自发声系统的句内自一致性对比值。
2. **`Vidu S3-Pro` 全表暂缓入表与硬件/显存标注对齐**：在返修验收前，表 1、表 2 速度/显存、表 3 及客观锐度/动态表（表 6）中本轮受损的 `Vidu S3-Pro` 数据均暂缓入表；表 2 的分辨率标注统一更新为 `768p`（对应官方 `--resolution 512` + 2× Refiner），并在表注明确区分 `L20D` 实测硬件、多卡合计显存（如 `TaoMate-R1` `153.6 GB = 2×76.8 GB`）与含模型加载的冷启动 CLI 帧率。
3. **长时 180 s 音画容器时长差统一口径**：已核出此前长时稳定性表中多套开源模型（含 `TaoMate-R1` `44.67 ms`、`Realita RefA2V` `44.67 ms`、`Vidu S3-Pro` `53.33 ms`、`Vidu S3-Mini` `135.67 ms` 等）存在同类 AAC 封装 priming 时长差混用短横线与具体毫秒数的不一致，接收侧将在定稿入表前对全部开源行统一按实测毫秒数与同一阈值口径重算对齐。
4. **`StreamEval-55`（`OmniJEV`）与 `Listening VLM Nat.`（`Qwen3-Omni`）补跑排期**：三套重型模型的重型评判指标将待本次返修包到齐验收后统一批跑补齐，并同步披露 `TaoMate-R1` 的 `StreamEval-55` 时长边界。
