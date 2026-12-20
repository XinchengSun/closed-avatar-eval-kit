# 麦克风稳压（Audio Leveling）实证提醒、根因定位与升级方案（v1 → v2）

> **实测演示视频**：[`media/gpt_live_duplex_leveling_demo.mp4`](../media/gpt_live_duplex_leveling_demo.mp4)（`7.0 MB`，`1:24`，`OpenVA-Dialogue · GPT-Live 全双工 WebRTC UDP`，MacBook Air Built-in 48 kHz 麦克风实录，实测用户讲话输入从 `-21.6 dBFS` 到 `-9.3 dBFS` 高峰值全程保持自然闭嘴倾听、0 嘴唇跟读）。

---

## 1. 协作者 2×2 消融实证结论（一线排查提醒）

在 `step_001500.pt`（RGLA 主动倾听适配器）实时联调中，协作者针对「输入音频源 × 是否开启麦克风稳压（soft-limiting）」完成了严格 **2×2 控制变量消融**：

| 音频源 | 不开启稳压（Raw） | 开启稳压（Soft-Limiting） | 观察结论 |
|---|---|---|---|
| **`turing_ch_16k.wav`**（高能量/高尖峰音频） | ❌ **效果最差**（倾听态易出现异常嘴唇跟读/开合漂移） | ✅ **效果恢复正常**（自然倾听、无嘴唇跟读） | 稳压直接消除高幅值/尖峰导致的分布偏移 |
| **协作者真实人声**（MacBook Air 麦克风实录） | ✅ 效果尚可 | ✅ **效果稳定可靠**（峰值 `-9.3 dBFS` 仍 0 跟读） | 原始录音量级较贴近训练分布，稳压兜底防止偶发爆音 |

**核心判断（已由代码根因证实）**：该现象**与说话人音色基本无关**，本质是**原始波形幅值/RMS 能量、瞬态尖峰（Crest Factor）及低频/频谱能量分布与 `step_001500.pt` 训练分布的偏移**。

---

## 2. 代码级精确根因定位（为什么乘 `<1` 系数就能大幅改善？）

检查主干音频编码路径 [`OpenVA-Dialogue/two_wav2vec2_rope_model0.py` (`get_audio2face_fea_other`, L866–L873)]() 可见：

```python
def get_audio2face_fea_other(self, audio, prev_audio, n):
    if prev_audio is not None:
        audio = torch.cat([prev_audio, audio], dim=1)
    # inputs = self.audio_processor(audio_list, ...)  # <-- 训练与推理均未做输入零均值单位方差归一化！
    audio2face_fea = self.audio_encoder_face_other(audio)["high_level"]
```

1. **原始 `float32` 波形直入 `WrapedWav2Vec`**：`Wav2Vec2Config()` 首层 `Conv1d(bias=False) -> GroupNorm(512, 512, eps=1e-5)` 直接在长达 **8 秒的滑动历史窗口** (`prev_audio + audio`) 上做通道内时域归一化。
2. **幅值敏感与尖峰污染机制**：
   - `step_001500.pt`（仅 12,288 参数的 rank-8 残差适配器）是在常规会话广播响度（活跃帧中位 RMS ≈ `0.045–0.055`，约 `-26 dBFS`）上微调的；
   - 当 8 秒流式缓存中混入静默段与高幅值尖峰（如 `peak = 0.8–1.0`、`act_p95_rms > 0.15`）时，尖峰把整窗方差拉大 `10×–100×`，同时改变 `eps=1e-5` 相对权重，导致 `audio_other_proj` 收到 **OOD（分布外）特征向量**，诱发基座 DyStream 固有的「语音驱动张嘴」泄漏（嘴唇跟读）。

---

## 3. 现有 v1 稳压 (`level_user_mic_hop`) 的 4 个隐藏短板 → 我们的 v2 升级方案

现有 `level_user_mic_hop(target_rms=0.05, exponent=0.75)` 按 200 ms hop 计算 RMS 并线性斜坡缩放（`gain <= 1.0`），仍存在 4 个可系统超越的工程短板：

| 短板 | v1 (`level_user_mic_hop`) 局限 | **v2 (`AdaptiveCausalMicLeveler`, `scripts/adaptive_mic_leveler.py`) 改进** |
|---|---|---|
| **① 200 ms 线性起音泄漏** | 静默后突遇大声词首，`linspace(1.0, 0.35, 3200)` 导致前 50–100 ms 爆破音几乎未衰减直冲编码器 | **10 ms 子帧非对称起音/释放包络**（`τ_attack = 10 ms` 瞬抓起音，`τ_release = 200 ms` 平滑回弹不抽吸） |
| **② 无帧内峰值封顶** | 若 200 ms 含 150 ms 静默 + 50 ms 尖峰，整帧 RMS `< 0.05` → `gain = 1.0`，`0.85` 尖峰直接穿透 | **零前瞻软拐点 `tanh` 峰值限幅器**（拐点 `0.18`、硬顶 `0.25`），保证任何瞬态爆破音绝不越界 |
| **③ 无直流偏置与次低频滤波** | 笔记本麦克风/原始 WAV 常含 DC 偏置（实测可达 `0.0017`）与 `<80 Hz` 喷麦/敲桌轰鸣 | **流式因果 1 阶 80 Hz 高通 + 去直流滤波器**（跨 hop 连续状态，零相位跳变、不损人声共振峰） |
| **④ 极轻声缺乏保底增益** | `gain <= 1.0` 对 `-38 dBFS` 轻声用户完全不抬升，陷入 `GroupNorm(eps)` 底噪区，倾听点头变木讷 | **VAD 门限受限双向分布对齐**：仅在活跃语音（`rms > 0.008`）上提供最高 `+6 dB` (`2.0×`) 轻柔抬升，静默段锁死 `gain = 1.0` 不放大底噪 |

- **计算开销**：纯 NumPy 因果逐 hop 处理，`200 ms` hop CPU 耗时 `< 0.1 ms`，**0 ms 前瞻额外延迟**，可直接无缝替换 `pipecat_dystream/gpt_live/` 与离线评测脚本中的 `level_user_mic_hop`。

---

## 4. 对公平评测（开源 + 闭源）的统一提醒

1. **禁止喂入削波/异常增益音频**：所有主动倾听测试必须使用本工具包冻结且经 SHA-256 校验的 `listen_user_126s_16k.wav`（`RMS = 0.0498 / -26.1 dBFS`，活跃中位 `0.0504`）；闭源平台通过虚拟麦克风注入时，**严禁系统混音器二次加增益导致削波**。
2. **预处理透明声明**：任何平台或前级链路若启用 AGC / 稳压 / 降噪（包括我方 `v1` 或 `v2` 稳压），必须在 `run_manifest.json` 的 `frontend_components` 中如实声明，且**仅作用于输入侧麦克风前端、严禁修改冻结测试题本身**。
3. **复现与诊断命令**：
   ```bash
   # 分析任意 WAV 的 RMS / Peak / Crest / 直流偏置 / 4 频段能量，并对比 v1 vs v2 稳压前后统计
   python3 scripts/adaptive_mic_leveler.py --analyze <path_to_wav>
   ```
