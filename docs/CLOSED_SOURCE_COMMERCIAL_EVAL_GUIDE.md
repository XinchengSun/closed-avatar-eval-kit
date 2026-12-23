# 闭源商用实时数字人平台（5 家）零浪费无头执行与预算手册（v1.3）

> **v1.3 架构升级说明**：
> - **默认推荐高精简代表档 `--tier compact`**（单平台 17–19 分钟，详见 [`docs/CLOSED_SOURCE_TASK_OUTLINE.md`](CLOSED_SOURCE_TASK_OUTLINE.md)），支持 `--tasks` 多账号无缝分片与断点续跑；
> - **低内存流式录制**：`MediaStreamRecorder` 已升级为磁盘缓存 JPEG + 严格挂钟 CFR 同步 + 单调对齐 RX 音频时间轴（180 秒 1080p 峰值内存 `< 30 MB`，零卡顿偏移）；
> - **单 Key 自动初始化**：Tavus / HeyGen / Anam 均自动发现或创建 Persona / Context / Voice / LLM，零手改 `run_manifest.json`；Nuance 已对齐官方 `https://api.nuancelabs.ai` 根路径与 `turns[]` 协议；Beyond 已补齐 `kind="agent"` JWT 与平滑流控。
> - **归档格式**：统一通过 `pack_submission.sh` 生成无压缩 `.tar` + `.tar.sha256`（含 fail-closed 密钥泄露扫描）。

---

## 1. 铁律：Phase 0 (`$0` Smoke Gate) vs. Phase 1 (Paid Production)

- **ZERO 水印 / ZERO 截断进论文**：Free / Sandbox 档**严禁用于产出任何最终论文格子**，仅作 Phase 0 冒烟门禁（验证鉴权、采样率、分片字节上限、口型起音、字幕采集、无水印、防断线）。
- **无代理直连测试**：WebRTC 延迟/卡顿评测必须在无 Clash/HTTP 代理的干净直连网络执行，并在每条 telemetry JSON 中记录实测 `wan_rtt_ms`。
- **双轨聆听混音（自动内置于 `common_recorder.py`）**：所有聆听任务（`T4 listening_5x126s`、`T3` 30 条聆听）均单独保存数字人原始回传音轨 `telemetry/<id>_avatar_rx.wav`（审校抢话/回声），同时将 `t=0` 对齐的驱动人声 WAV 混入 MP4（确保 `verify_submission.py >= -55 dB` 与本地 Qwen3-Omni 口径与开源基线 100% 一致）。

| 平台 (`system_id`) | Phase 0 (`$0` 免费门禁) | Phase 1 付费档位 & 会话切分上限 | 全量消耗（含 15% 冗余） | 费用 | 无头脚本 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Anam** (`anam`, Cara-4.1) | Free 30m 跑 `--mode smoke`（~2m）：验证 24kHz Passthrough + `end_sequence()` + 原生 `session.send_user_audio` 全栈中文 | **Explorer**（250m、去水印、单次 **10m 上限**、`F2F-100` 拆 **5** 会话、无限单图 Custom） | 86–105 min | **`$49`** | `scripts/closed_eval/run_closed_anam.py` |
| **Beyond Presence** (`beyond`, Genesis*) | Free 25–50m 跑 `--mode smoke`（~1m）：`POST /v1/sessions` + LiveKit `DataStreamAudioOutput` (16kHz, `bey-avatar-agent`) | **Build**（100m、单次 **15m 上限**、`F2F-100` 拆 **3–4** 会话、`Fixed` 1080p、`renderer_only_s2v`）*备选 Starter €50* | 71–85 min | **`~$17`** *(€15)* | `scripts/closed_eval/run_closed_beyond.py` |
| **Tavus CVI** (`tavus`, Phoenix/PAL) | Free 20–25m 跑 `--mode smoke`（~3m）：`daily-python==0.40.0` Echo 16kHz **70ms 分片 (`<3.7KB < 4096B`)** + `done: true` + PAL | **Builder**（175m、去水印、单次 **15m/900s 上限**、`Fixed`、`StreamEval-55` 合 **2** 会话破 30s 低消） | 82–98 min | **`$59`** *(Core-30 Starter `$22`)* | `scripts/closed_eval/run_closed_tavus.py` |
| **HeyGen LiveAvatar** (`heygen`) | ① `--mode sandbox`（**0 积分**）全调通 LITE WS 24kHz Base64 ≤1MB；② `--mode smoke`（2 Free 积分）；③ **升 Essential 后必跑 `--mode keepalive-gate`（130s `session.keep_alive` 45s 保活验证）** | **Essential**（1,100 cr、去水印、单次 **20m 上限**、LITE 1cr/m、FULL 2cr/m；锁定 `Custom 720p` 或 `Fixed 1080p`） | 109–145 cr | **`$99`** | `scripts/closed_eval/run_closed_heygen.py` |
| **Nuance Labs** (`nuance`, Nuplex 1.0) | ① `$0` 注册 `platform.nuancelabs.ai` 验自助 `nk_`（排队则直接砍）；② 充 `$10` 跑 `--mode smoke`（`$0.05` 英文闭环） | **Prepaid**（`$10` = 100m 按秒计费、`closed_e2e_only`、`en_only_platform`、`Fixed`） | 35–42 min | **`$10`** *(可选)* | `scripts/closed_eval/run_closed_nuance.py` |

- **预算总计**：3 平台最高性价比 MVP = **`$76`**（Anam+Beyond+Nuance）；3 平台零排队 MVP = **`$125`**（Anam+Beyond+Tavus）；5 平台全 160 格 = **`$234–$271`**（全部排除视频计费版 `AMC-452`，立省 `$500–$750+`）。

---

## 2. 论文三表口径强制规则（已同步 `7_our_appended_assets.tex`）

1. **Table 2 `Chunk (s)`**：全部 5 家云端 WebRTC API 均为 **`N/A`**（WebRTC 播放平滑缓冲掩盖服务端真实分块）。
2. **Table 2 `Render TTFF`**：热连接下严禁用 `t_first_video_ms - t_request_sent_ms`，统一使用 `detect_warm_onset()`（`min(t_rx_audio_onset, t_lip_roi_onset > base+3σ) - t_tx_first_audio_chunk`），附注实测 `wan_rtt_ms`。
3. **Beyond Presence (`*`)**：`eval_scope="closed_modular"` + `frontend_profile="renderer_only_s2v"` + `avatar_mode="fixed"`；`Voice ID / WER / E2E Resp. / Barge-In / AMC-452` 全部 **`N/A`**。
4. **Nuance Labs (`Nuplex 1.0`)**：`eval_scope="closed_e2e_only"` + `language_mode="en_only_platform"`；无音频直驱，`StreamEval` 与 `Render TTFF` 为 **`N/A`**，`Sync-C/D` 与 `Face ID (^r)` 在 `e2e_conv/` 英文回复上评测；`long_180s_en.mp4` 采用 4 段冻结英文故事 prompt 每 ~45s 注入维持连续 185s；`listening_5x126s` 轮换 stock 形象（Mira/Emma/Nora）跑 5 次 126s 填 `p1..p5.mp4`。

---

## 3. 一键执行与验收命令

```bash
# 0. 运行零成本全链路自检（无需 API Key，$0）
python3 scripts/closed_eval/test_closed_eval_e2e.py

# 1. Phase 0 免费冒烟门禁（示例：Anam / HeyGen Sandbox）
python3 scripts/closed_eval/run_closed_anam.py   --mode smoke   --kit-dir . --out-dir ./submissions/anam_smoke
python3 scripts/closed_eval/run_closed_heygen.py --mode sandbox --kit-dir . --out-dir ./submissions/heygen_sandbox

# 2. Phase 1 付费正式采样（自动断点续跑 + BudgetGuard 预算熔断）
python3 scripts/closed_eval/run_closed_anam.py   --mode prod --tier full --kit-dir . --out-dir ./submissions/anam
python3 scripts/closed_eval/run_closed_beyond.py --mode prod --tier full --kit-dir . --out-dir ./submissions/beyond
python3 scripts/closed_eval/run_closed_tavus.py  --mode prod --tier full --kit-dir . --out-dir ./submissions/tavus
python3 scripts/closed_eval/run_closed_heygen.py --mode keepalive-gate --kit-dir . --out-dir ./submissions/heygen_ka
python3 scripts/closed_eval/run_closed_heygen.py --mode prod --tier full --avatar-mode custom --kit-dir . --out-dir ./submissions/heygen
python3 scripts/closed_eval/run_closed_nuance.py --mode prod --kit-dir . --out-dir ./submissions/nuance

# 3. 硬门禁验收 + 防密钥扫描 + 无压缩 .tar 打包回传（高精简档填 compact，全量档填 full）
bash scripts/pack_submission.sh ./submissions/<system_id> ./eval_ws auto compact
```
