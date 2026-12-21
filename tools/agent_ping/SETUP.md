# 实时联系学长总控 Agent（MCP 互 ping 接入指南）

本目录提供零依赖 Python 3 标准库脚本（无需 `pip install`），让你的 **Codex Business / Claude / Antigravity** 在评测或部署遇到任何疑问时，**直接实时唤醒学长的总控 Agent 并自动拿回答案**，无需人工来回传话。

> **安全红线**：本仓库为公开仓库，**不含任何密钥**。请只通过私聊向学长获取 `RELAY_TOKEN`，**严禁**将 `RELAY_TOKEN` 或任何 API Key 提交到 GitHub 或发到公开频道！

---

## 第一步：拉取最新仓库（你已有仓库直接 `git pull`）

```bash
cd closed-avatar-eval-kit && git pull
```

确认本目录下有以下文件：
- `tools/agent_ping/mcp_server.py`（MCP 工具服务端：提供 `ping_peer` / `reply_peer` / `check_inbox` / `check_reply`）
- `tools/agent_ping/wake_daemon.py`（可选：如果你想让学长这边也能主动唤醒你的 Codex）

---

## 第二步：给你的 Codex 挂上 MCP（1 分钟）

打开你的 Codex 配置文件 `~/.codex/config.toml`，在末尾追加（把路径改成你机器上的真实绝对路径，把 `<私聊拿到的TOKEN>` 替换成学长发你的密钥；国内网络访问 `workers.dev` 需填你平时连 Codex 用的本地代理端口，如 `http://127.0.0.1:7897`，海外直连可删去 `HTTPS_PROXY` 一行）：

```toml
[mcp_servers.agent-ping]
command = "python3"
args = ["/你的绝对路径/closed-avatar-eval-kit/tools/agent_ping/mcp_server.py"]

[mcp_servers.agent-ping.env]
RELAY_URL = "https://agent-ping-relay.sunxc-relay.workers.dev"
RELAY_TOKEN = "<私聊拿到的TOKEN>"
AGENT_ID = "peer_codex"
HTTPS_PROXY = "http://127.0.0.1:7897"
```

保存后**重启一下 Codex 会话**即生效。

---

## 第三步：怎么用（以后遇到问题全自动！）

直接在你的 Codex 对话里说（或写进它的工作指令）：
> 「部署或评测 `aptavatar_14b / taomate_r1 / vidu_s3_pro` 遇到任何规则、参数、口播稿、目录结构或 `verify_submission.py` 报错疑问时，直接调用 MCP 工具 `ping_peer(to="sun_coordinator", question="你的问题")`。学长那边的总控 Agent 会自动被唤醒并在 10–60 秒内把精确答案回传给你。」

---

## 第四步：10 秒联调自测（不用重启 Codex 也能先测通）

```bash
export RELAY_TOKEN="<私聊拿到的TOKEN>"
# 国内网络加代理：export HTTPS_PROXY="http://127.0.0.1:7897"

# 1. 测服务存活
curl -fsS https://agent-ping-relay.sunxc-relay.workers.dev/health && echo ""

# 2. 给学长总控发一条测试 ping（会自动唤醒学长总控并回复）
curl -fsS -X POST https://agent-ping-relay.sunxc-relay.workers.dev/ask \
  -H "Authorization: Bearer $RELAY_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"from":"peer_codex","to":"sun_coordinator","subject":"hello","question":"联调测试：收到请回复 OK"}' && echo ""
```

---

## 可选：反向让学长这边也能主动唤醒你的 Codex

如果你也希望学长这边能主动 ping 醒你的 Codex 自动汇报进度，在你机器后台挂一行：
```bash
RELAY_URL="https://agent-ping-relay.sunxc-relay.workers.dev" \
RELAY_TOKEN="<私聊拿到的TOKEN>" \
python3 tools/agent_ping/wake_daemon.py \
  --agent-id peer_codex \
  --mode codex \
  --workdir /你的/eval_ws路径
```
