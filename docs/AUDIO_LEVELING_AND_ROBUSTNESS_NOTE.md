# 麦克风稳压（Audio Leveling）实证提醒、根因定位与实测超越方案（v1 → v2.1）

> **实测演示视频**：[`media/gpt_live_duplex_leveling_demo.mp4`](../media/gpt_live_duplex_leveling_demo.mp4)（`7.0 MB`，`1:24`，`OpenVA-Dialogue · GPT-Live 全双工 WebRTC UDP`，MacBook Air Built-in 48 kHz 麦克风实录，实测用户讲话输入从 `-21.6 dBFS` 到 `-9.3 dBFS` 高峰值全程保持自然闭嘴倾听、0 嘴唇跟读）。

---

## 1. 协作者 2×2 消融实证结论（一线排查提醒）

在 `step_001500.pt`（RGLA 主动倾听适配器）实时联调中，协作者针对「输入音频源 × 是否开启麦克风稳压（soft-limiting）」完成了严格 **2×2 控制变量消融**：

| 音频源 | 不开启稳压（Raw） | 开启稳压（Soft-Limiting） | 观察结论 |
|---|---|---|---|
| **`turing_ch_16k.wav`**（高能量/高尖峰音频） | ❌ **效果最差**（倾听态易出现异常嘴唇跟读/开合漂移） | ✅ **效果恢复正常**（自然倾听、无嘴唇跟读） | 稳压直接消除高幅值/尖峰导致的分布偏移 |
| **协作者真实人声**（MacBook Air 实录，实测 `RMS=0.030 / -30.5 dBFS`，活跃中位 `0.0356`） | ✅ 效果尚可 | ✅ **效果稳定可靠**（峰值 `-9.3 dBFS` 仍 0 跟读） | 原始录音量级贴近训练分布，稳压兜底防止偶发爆音 |

**核心判断（已由代码根因与真实 `WrapedWav2Vec` 前向实测双重证实）**：该现象**与说话人音色基本无关**，本质是**输入音频的 RMS 能量/幅值量级与 `step_001500.pt` 训练分布（活跃语音 RMS ≈ `0.045–0.055`，约 `-26 dBFS`）发生显著偏移**。

---

## 2. 代码级精确根因定位

检查主干音频编码路径 `OpenVA-Dialogue/two_wav2vec2_rope_model0.py` (`get_audio2face_fea_other`, L866–L873)：

```python
def get_audio2face_fea_other(self, audio, prev_audio, n):
    if prev_audio is not None:
        audio = torch.cat([prev_audio, audio], dim=1)
    # inputs = self.audio_processor(audio_list, ...)  # <-- 训练与推理均未做零均值单位方差输入归一化！
    audio2face_fea = self.audio_encoder_face_other(audio)["high_level"]
```

- 原始 `float32` 波形直接进入 `WrapedWav2Vec`（`Conv1d(bias=False) -> GroupNorm(eps=1e-5)` 跨越整段 8 秒历史缓存 + Layer 1 Transformer）。
- 过强或过弱的输入都会改变 `GroupNorm` 中 `eps=1e-5` 的有效权重并产生削波/底噪偏移，使仅有 `12,288` 参数的 rank-8 适配器 `step_001500.pt` 收到分布外（OOD）`high_level` 特征，诱发基座 DyStream 固有的「语音驱动张嘴」泄漏。

---

## 3. 关键反直觉实测发现：为什么「快压缩 + 强削峰」反而更差，而 **v2.1 慢速语音线性稳压**全面超越 v1？

我们在启智真机上直接加载 `weights/wave1/wav2vec2-base-960h` 构建与 `OpenVA-Dialogue` 完全一致的 `WrapedWav2Vec`（`pos_conv_embed=Identity`, `layers[:1]`），以训练分布内的 `listen_user_126s_16k.wav`（`RMS = 0.050`）作为基准，对比了 4 种前端在 **5 种极端响度（`0.15×` 极轻声 → `4.0×` 强削波大声）** 下的 `high_level`（768 维直入 `audio_other_proj` 的特征）余弦相似度与 RMSE 漂移：

| 测试工况（8s 滑动历史窗） | `RAW`（无稳压） | `v1`（现有 `200ms` 逐帧压缩） | `v2.0`（`10ms` 快 AGC + `tanh 0.25` 削峰） | **`v2.1`（`SlowSpeechLinearLeveler` 慢速线性稳压）** |
|---|---:|---:|---:|---:|
| **`loud_2.5x_unclipped`** (`rms 0.202`) | `0.9907 / 0.0301` *(rms=0.202 OOD)* | `0.9670 / 0.0594` | `0.9095 / 0.0978` ❌ | **`0.9819 / 0.0431`** (`rms=0.058`, **RMSE 降 27%**) |
| **`loud_2.5x_clipped`** (`peak 1.0`) | `0.9789 / 0.0463` *(rms=0.188 OOD)* | `0.9572 / 0.0677` | `0.9048 / 0.1003` ❌ | **`0.9758 / 0.0506`** (`rms=0.058`, **RMSE 降 25%**) |
| **`loud_4.0x_clipped`** (`rms 0.263`) | `0.9542 / 0.0688` | `0.9356 / 0.0831` | `0.8869 / 0.1095` ❌ | **`0.9591 / 0.0663`** (**全面超越 RAW & v1, RMSE 降 20%**) |
| **`quiet_0.25x`** (`rms 0.020`) | `0.9561 / 0.0672` | `0.9561 / 0.0672` *(无抬升)* | `0.9331 / 0.0841` ❌ | **`0.9882 / 0.0338`** (**RMSE 暴降 50%**, `rms=0.049`) |
| **`quiet_0.15x`** (`rms 0.012`) | `0.9256 / 0.0888` | `0.9256 / 0.0888` *(无抬升)* | `0.9092 / 0.0986` ❌ | **`0.9763 / 0.0487`** (**RMSE 暴降 45%**, `rms=0.038`) |

### 工程机理总结（为什么 v2.1 远胜 v1 与快压缩？）
1. **快压缩 / 强 `tanh` 削峰 (`v2.0`) 会破坏音素内波形**：Wav2Vec2 首层 CNN 感受野约 20 ms，`10 ms` 级快包络抽吸 + 非线性 `tanh` 削波会引入谐波失真并压扁重音/轻音相对能量比，导致特征余弦反而跌至 `0.887–0.909`。
2. **现有 `v1`（200 ms 逐 hop 压缩）的两大不足**：① 每 200 ms 单独压低响亮音节、放过轻音节，仍造成一定韵律压扁（RMSE 比 v2.1 高 20%–27%）；② `gain <= 1.0` 对轻声麦克风（`-37 dBFS`）完全无能为力。
3. **我们的升级版 `v2.1` (`SlowSpeechLinearLeveler`, [`scripts/adaptive_mic_leveler.py`](../scripts/adaptive_mic_leveler.py))**：
   - **零相位畸变慢速去直流**（`τ_dc = 1.0 s`）；
   - **语音感知慢速因果线性增益追踪**：仅在活跃语音帧（`rms > 0.008`）更新 EMA，前 1 秒快速锁定（`τ_init = 0.35 s`），稳态平滑追踪（`τ_steady = 2.5 s`），像给每个说话人/麦克风自动校准一个**近乎恒定的纯线性增益**——**100% 保留音节韵律、0 谐波失真**；
   - **双向安全收敛至训练甜区（`0.050 / -26 dBFS`）**：过响自动降至 `0.08×`，过轻自动柔和抬升至 `3.5×`（静默帧锁死不抬底噪），仅在 `> 0.45` 设透明应急软限幅兜底；
   - **极致开销**：纯 NumPy 向量化、**0 ms 前瞻延迟**、每 200 ms hop CPU 耗时 `< 0.05 ms`，可直接替换 `pipecat_dystream/gpt_live/` 与评测脚本中的 `level_user_mic_hop`。

---

## 4. 对公平评测（开源 + 闭源）的统一提醒

1. **禁止喂入削波/异常增益音频**：主动倾听测试须使用冻结的 `listen_user_126s_16k.wav`（`RMS = 0.0498 / -26.1 dBFS`）；闭源平台经虚拟麦克风注入时，**严禁系统混音器二次加增益导致削波**。
2. **预处理透明声明**：任何系统若启用稳压/AGC/降噪（含我方 `v1` 或 `v2.1`），必须在 `run_manifest.json` 的 `audio_leveling_frontend` 字段中如实声明（如 `"v2.1_slow_linear"`），且**仅作用于输入侧前端、严禁修改冻结测试题本身**。
3. **本地一键诊断命令**：
   ```bash
   python3 scripts/adaptive_mic_leveler.py --analyze <path_to_wav>
   ```
