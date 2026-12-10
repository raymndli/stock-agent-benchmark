# PiAgent 架构回归与多轮个股分析改造方案

> **编写日期**：2026-12-07  
> **改造范围**：个股分析 Agent 本体 4 大模块（`proxy_mcp` 适配、Pi 原生 Extension、配置与提示词、多轮交互与 RPC 客户端）  
> **明确边界**：本期**不改动** Benchmark 裁判与评测链路（`eval_runner.py`、`eval_judge/`、`judge.py`、`inspect_eval.py` 保持完全兼容，确保既有 400+ 项单测零破坏）；待 Agent 本体与多轮实盘稳定后，再另行推进评测侧对齐。  
> **协作规范**：本文档与全部 `.md` 文件由 Gemini 维护；所有 `.py` / `.ts` / `.json` 代码与测试按原子子任务交由本地 Codex CLI（`-m gpt-6.2-sol -s workspace-write`）落地并经 `git diff` 与 `.venv/bin/pytest` 验收。

---

## 一、改造目标与核心原则

1. **零修改 PiAgent 源码**：不 fork、不魔改 `piagent/` 及全局安装的 `@earendil-works/pi-coding-agent@1.6.0`，全部通过 Pi 官方扩展点（MCP、`Extension`、`settings.json`、`--system-prompt`、`--mode rpc` / TUI）完成接入。
2. **100% 原文直传、解除 20KB 硬截断**：充分利用 DeepSeek V4 官方 **1,000,000 tokens（1M）** 上下文窗口（最大输出 384K，思考默认 64K，缓存命中最高 50 倍折扣），默认不做 20KB 或 200KB 人为截断，将经过 `proxy_mcp` 去噪与紧凑排版后的完整财报、公告与年报原文无损送给模型。
3. **撞线时金融级安全兜底**：常态下不改写历史消息前缀（吃满 DeepSeek 前缀缓存）；仅在真正逼近上下文窗口或触发 `overflow` 时，由 Pi 原生 Compaction 调度触发我们定制的**金融研究账本（Research Ledger）**压缩并自动恢复，防止默认代码压缩模板丢掉精确财务数字与口径。
4. **完整原生多轮个股分析能力**：同时提供 **交互式终端 TUI（`chat_stock.py`）** 与 **Python 程序化异步多轮客户端（`pi_agent.py` / `PiStockSession`）**，支持多轮聚焦追问、跨股同截面对比、`as_of` 时点防漂移、断点续聊（`--continue` / `--resume`）与分支推演（`/tree` / `/fork`）。

---

## 二、总体架构与组件分工

```mermaid
flowchart TB
    subgraph ENTRY["4. 多轮入口与宿主层（本次新增）"]
        CHAT["chat_stock.py<br/>薄启动器 → 拉起 Pi 原生 TUI"]
        RPC["pi_agent.py (PiStockSession)<br/>Python 异步多轮客户端 → 驱动 pi --mode rpc"]
    end

    subgraph PI["PiAgent 1.6.0 原生引擎（0 源码改动）"]
        LOOP["agent-loop + agent-session<br/>DeepSeek 1M 流式调用 · 思考链回传 · 并发工具 · 重试/溢出恢复"]
        SESS["session-manager + compaction<br/>树状 JSONL 持久化 · --continue/--resume · /tree · 压缩调度"]
        MCPC["builtin:mcp Client<br/>stdio 子进程管理 · tools/list & tools/call"]
    end

    subgraph EXT["2. Pi 项目扩展与配置（本次新增）"]
        SET[".pi/settings.json<br/>DeepSeek modelOverrides 压缩缓冲 · sessionDir"]
        HOOK[".pi/extensions/stock-research.ts<br/>• tool_result: 从 structuredContent 还原100%原文<br/>• before_agent_start/tool_call: 多轮标的与 as_of 锁<br/>• session_before_compact: 金融研究账本压缩<br/>• /stock /asof /evidence /export-report 命令"]
        PROM["prompts/<br/>stock_analyst_sop.md (不动)<br/>+ stock_multiturn_addon.md (新增)"]
    end

    subgraph PROXY["1. 金融数据底座（已有 + 微调）"]
        SRV["proxy_mcp/server.py (6只读工具)<br/>多源路由 · PIT as_of · 预计算 · 缓存 · proxy_trace.jsonl<br/>新增 EVAL_MODEL_FORMAT=compact + EVAL_MAX_RESPONSE_BYTES=0"]
    end

    CHAT --> LOOP
    RPC --> LOOP
    SET -.-> SESS
    PROM -.-> LOOP
    LOOP <--> HOOK
    LOOP <--> SESS
    LOOP <--> MCPC
    MCPC <-->|"stdin/stdout JSON-RPC"| SRV
```

### 职责边界一览表

| 能力归属 | 直接复用 PiAgent 原生 | 我们另外编写 / 改造的部分 |
| :--- | :--- | :--- |
| **LLM 对话循环与思考链** | DeepSeek V4 调用、流式输出、`reasoning_content` 回传、并发工具执行、自动重试 | 无需编写 |
| **多轮会话与界面** | JSONL 会话持久化、`--continue`/`--resume`、`/tree`/`/fork`、全屏 TUI、`--mode rpc` | `chat_stock.py`（启动封装）+ `pi_agent.py`（RPC Python 客户端） |
| **金融数据与风控** | MCP Client（`stdio` 进程拉起与 JSON-RPC 通信） | `proxy_mcp/`（6 工具多源路由、PIT、指标计算、新增 `EVAL_MODEL_FORMAT=compact`） |
| **破 20KB 截断与金融多轮护栏** | `tool_result` / `before_agent_start` / `tool_call` / `session_before_compact` 扩展钩子 | `.pi/extensions/stock-research.ts` + `.pi/settings.json` |
| **投研规范与多轮交互语气** | `--system-prompt` & `--append-system-prompt` | 复用 `prompts/stock_analyst_sop.md`，新增 `prompts/stock_multiturn_addon.md` |

---

## 三、4 大模块详细改造设计

### 模块 1：`proxy_mcp/server.py` 适配（紧凑文本 + 零截断，100% 向后兼容）

- **现状**：
  - `proxy_mcp/server.py` 已支持通过环境变量 `EVAL_MAX_RESPONSE_BYTES=0` 关闭字节截断（同时自动令 `truncate_publications=False`，保留公告/新闻完整正文）。
  - 但 MCP `call_tool()` 目前固定把 `response.model_dump_json()` 填入 `TextContent`，未使用已写好的 `format_tool_response_for_model()`（紧凑 Markdown 表格/编号条目，比 JSON 省 38%–45% token 且更利于模型阅读）。
- **改造点**：
  1. 在 `create_server(proxy, *, model_format: Literal["json", "compact"] = "json")` 增加 `model_format` 参数；
  2. 在 `main()` 中读取环境变量 `EVAL_MODEL_FORMAT`（默认 `"json"`，避免破坏现有 `eval_runner.py`、`eval_judge/loader.py` 及 `tests/test_proxy_core.py` 的断言；设置为 `"compact"` 时，`TextContent` 输出 `format_tool_response_for_model(tool_name, response)`）；
  3. **`structured_content` 保持不变**，始终返回完整的 `response.model_dump(mode="json")`，供 Pi 扩展、trace 对账与后续评测无损使用。
- **涉及文件**：
  - 修改 `stock_eval_agent/proxy_mcp/server.py`
  - 补充 `stock_eval_agent/tests/test_proxy_core.py`（验证 `EVAL_MODEL_FORMAT=compact` 与 `EVAL_MAX_RESPONSE_BYTES=0` 组合行为，同时确保原有测试全绿）

---

### 模块 2：Pi 项目配置与金融扩展（`.pi/settings.json` + `.pi/extensions/stock-research.ts`）

#### 2.1 项目级声明配置：`stock_eval_agent/.pi/settings.json`
```json
{
  "sessionDir": "logs/pi_sessions",
  "compaction": {
    "enabled": true,
    "reserveTokens": 200000,
    "keepRecentTokens": 32000,
    "modelOverrides": {
      "deepseek/deepseek-flash": {
        "reserveTokens": 200000,
        "keepRecentTokens": 32000
      },
      "deepseek/deepseek-v4-pro": {
        "reserveTokens": 200000,
        "keepRecentTokens": 32000
      }
    }
  }
}
```
- **参数逻辑**：DeepSeek V4 为 `1,000,000` tokens 窗口；`reserveTokens = 200000` 意味着累计用到约 **800K tokens** 才触发自动压缩——既充分释放 1M 长上下文红利（平时不压缩、100% 吃满 50 倍缓存），又为思考输出（64K–128K）及 Pi 中文估算偏差（`chars / 4`）留足安全垫。未来若迁至公司 128K 模型，只需在 `modelOverrides` 新增一行对应模型配置即可。

#### 2.2 金融原生扩展：`stock_eval_agent/.pi/extensions/stock-research.ts`（拆出纯逻辑模块 `stock-research-core.ts` 以便单测）

1. **Hook 1：`tool_result` —— 100% 解除 Pi 默认 20KB MCP 截断**
   - 仅拦截 `mcp__stock_eval_proxy__*` 工具；
   - 读取 `event.structuredContent` 中 Pi 保留的完整 `CallToolResult.content`（未截断原文）；
   - 按环境变量 `STOCK_PI_MAX_TOOL_BYTES` 控制上限（**默认 `0`，即不截断、100% 原样还原**；若显式设正整数则按 UTF-8 字节边界安全截断）；
   - 返回 `{ content: restoredContent, structuredContent: event.structuredContent, details: { ...event.details, fullOutputPath: undefined, untruncatedRestored: true } }`；
   - 若 Pi 此前因超 20KB 在 `/tmp` 创建了 `event.details.fullOutputPath` 临时文件，顺手异步清理，避免临时文件堆积。

2. **Hook 2：`session_start` / `before_agent_start` / `tool_call` —— 个股多轮研究状态与 PIT `as_of` 时点锁**
   - **状态模型**（`StockResearchState`）：
     - `primarySymbol?: string`（当前主研究标的，如 `600519.SH`）
     - `trackedSymbols: string[]`（包含多轮跨股对比新增的标的，如 `["600519.SH", "000858.SZ"]`）
     - `asOf?: string`（锁定研究截止时点，如 `2026-11-29`）
     - `strictAsOf: boolean`（默认 `true`，禁止调用超过锁定 `as_of` 的未来日期）
     - `fetchedTools: Array<{ toolName, symbol, asOf, startDate?, endDate?, status?, timestamp }>`（本会话已查工具记录，用于 `/evidence` 展示与防重复查数）
   - **状态初始化与会话恢复**：
     - 首次启动从环境变量 `STOCK_SYMBOL`、`STOCK_AS_OF`、`STOCK_STRICT_AS_OF` 初始化；
     - 每次变更通过 `pi.appendEntry("stock-research-state", state)` 写入 Pi 会话树；在 `session_start` / `session_tree` / `session_switch` 时从当前分支恢复最新状态，确保 `--continue`、`--resume`、`/tree` 切换分支时研究上下文绝对一致。
   - **缓存友好的上下文注入（`before_agent_start`）**：
     - **不改写 System Prompt 前缀**（避免破坏 DeepSeek 50 倍前缀缓存）；
     - 仅在首轮或研究锚点（标的 / `as_of`）发生变化时，通过返回值 `{ message: { customType: "stock-state", content: "...", display: false } }` 追加一条简洁内部状态提示给模型（指明主标的、锁定 `as_of` 与已查快照）。
   - **调用前 PIT 护栏（`tool_call`）**：
     - 针对 `mcp__stock_eval_proxy__*` 调用：
       - 若模型漏传 `as_of` 且会话已锁定 `asOf`：自动补全 `event.input.as_of = state.asOf`；
       - 若模型漏传 `symbol` 且会话仅聚焦单标的 `primarySymbol`：自动补全 `event.input.symbol = state.primarySymbol`；
       - 若 `strictAsOf=true` 且模型传入的 `as_of` 晚于锁定 `state.asOf`：返回 `{ block: true, reason: "..." }` 拦截并要求模型使用锁定时点，彻底杜绝多轮 PIT 穿越；
       - 自动记录跨股对比出现的新 `symbol` 到 `trackedSymbols`。

3. **Hook 3：`session_before_compact` —— 金融研究账本（Research Ledger）定制压缩**
   - 若环境变量 `STOCK_DISABLE_COMPACTION=1` 且 `event.reason === "threshold"`：返回 `{ cancel: true }`（为后续单轮评测隔离预留，但 `overflow` 溢出兜底和用户手动 `/compact` 仍放行）；
   - **金融感知序列化**：不复用 Pi 默认把工具回包暴力截成 2,000 字符的 `serializeConversation`，改为保留：
     - 全部用户提问与助手结论；
     - 每个工具回包的 `status`/`source`/`as_of`/`warnings`/`summary` 全文 + 关键财务/估值/公告片段（按合理预算如单条 12,000 字符保留，避免把压缩请求本身撑爆）；
   - **金融研究账本提示词**：调用 `ctx.modelRegistry.complete(ctx.model, ...)`，在有 `previousSummary` 时做增量合并，强制输出 5 段结构化中文账本：
     1. **研究锚点**（主标的、对比标的、锁定 `as_of`、交易日对齐说明）
     2. **已核验核心数值台账**（保留精确原值与亿元换算、报告期、累计/单季口径、快照日期与来源）
     3. **数据异常、冲突与局限**（所有 `values_withheld`、`conflict`、`empty`/`timeout` 与已排除项）
     4. **已调用工具与参数清单**（防压缩后重复查数）
     5. **当前追问主线与待核验问题**
   - 若摘要生成失败或被取消，返回 `undefined` 安全回退 Pi 默认压缩，不中断会话。

4. **交互式投研斜杠命令（`pi.registerCommand`）**
   - `/stock <symbol> [as_of]`：切换/锁定当前研究主标的（可选同时更新 `as_of`）；
   - `/asof <YYYY-MM-DD|ISO|unlock>`：查看、锁定或解锁研究截止时点；
   - `/evidence`：在终端打印本会话已调用的金融工具、标的、状态、时间窗与告警清单；
   - `/export-report [path]`：将本会话最近一条助手回复导出为 `.md` 文件（默认 `logs/chat_reports/<symbol>_<as_of>_<timestamp>.md`）。

---

### 模块 3：提示词动静分离（`prompts/`）

- **`stock_eval_agent/prompts/stock_analyst_sop.md`**：**保持一字不改**（确保现有 `test_sop_prompt.py` 与单轮研报规范完全稳定）。
- **新增 `stock_eval_agent/prompts/stock_multiturn_addon.md`**（约 400–600 字，严禁出现任何评测术语）：
  - **首轮综合研究**：当用户要求全面分析标的时，严格遵守主 SOP 的 4 段骨架与 `2.1–2.4` 模块顺序；
  - **后续多轮追问**：直接围绕用户当前聚焦问题作答，无需每轮重复输出完整四段大纲；优先复用本会话已获取并核验的原始工具数据，仅在存在明确增量需求（新指标、新时间窗、关键词专项公告或新对比标的）时补调工具；
  - **跨股横向对比**：对比多只股票时保持同一 `as_of` 截面、统一复权口径、统一财务报告期与金额单位（亿元），并明确标出各标的数据差异或缺失项；
  - **全轮红线不松懈**：每一轮追问依然严守不编造数字、区分累计/单季口径、注明来源与日期、禁给买卖建议与目标价的合规底线。

---

### 模块 4：多轮交互入口与程序化 RPC 客户端（`chat_stock.py` + `pi_agent.py`）

#### 4.1 交互式终端多轮入口：`stock_eval_agent/chat_stock.py`
- **定位**：给研究员直接用的多轮投研终端启动器，薄封装直接拉起 **Pi 原生全屏 TUI**。
- **核心参数**：
  - `--symbol`（可选；提供时自动校验标准化如 `600519.SH` 并通过 `STOCK_SYMBOL` 锁定）
  - `--as-of`（可选；默认北京时间今日，如 `2026-12-07`，通过 `STOCK_AS_OF` 锁定）
  - `--model`（默认 `deepseek/deepseek-flash`）
  - `--thinking`（默认 `low`，可选 `off`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`）
  - `--provider-mode`（`routed` / `stub`，默认读 `.env` 或 `routed`）
  - `--session-dir`（默认 `logs/pi_sessions`）
  - `--continue` / `--resume` / `--session-id` / `--name`（直通 Pi 原生会话管理）
  - `--initial-prompt` / `--auto-analyze`（可选：指定首轮提问，或带 `--symbol` 时自动发起“请对股票 `<symbol>` 进行全面分析，截止日期为 `<as_of>`。”；默认不加时进入交互输入框自由提问）
- **内部适配行为**：
  1. 读取 `stock_eval_agent/.env` 补齐未设环境变量；
  2. 设置 `EVAL_MODEL_FORMAT=compact`、`EVAL_MAX_RESPONSE_BYTES=0`、`STOCK_PI_MAX_TOOL_BYTES=0`、`EVAL_RUN_ID`、`EVAL_TRACE_LOG_PATH=logs/pi_sessions/traces/<run_id>.proxy_trace.jsonl`；
  3. 组装 `pi` 命令：
     - `--approve --no-context-files --no-skills --no-prompt-templates`
     - `--tools mcp__stock_eval_proxy__get_prices,mcp__stock_eval_proxy__get_financials,mcp__stock_eval_proxy__get_valuation,mcp__stock_eval_proxy__get_market_context,mcp__stock_eval_proxy__get_news,mcp__stock_eval_proxy__get_announcements`
     - `--extension .pi/extensions/stock-research.ts`
     - `--system-prompt prompts/stock_analyst_sop.md`
     - `--append-system-prompt prompts/stock_multiturn_addon.md`
     - `--session-dir <dir>` 及透传的会话/模型参数；
  4. 在 `stock_eval_agent/` 工作目录下拉起 Pi 交互进程，透传标准终端 IO。

#### 4.2 程序化异步多轮客户端：`stock_eval_agent/pi_agent.py`（`PiStockSession`）
- **定位**：基于 Pi 原生 `--mode rpc` 的长驻子进程封装，供 Python 脚本、后续 Web/机器人前端及未来的多轮评测直接调用。
- **核心设计**：
  - 单个 `PiStockSession` 实例对应 **1 个长驻 `pi --mode rpc` 进程 + 1 个常驻 `proxy_mcp` 子进程**（多轮零冷启动）；
  - 严格遵守 `piagent/packages/coding-agent/docs/rpc.md` 的 LF（`\n`）二进制分帧协议读取 stdout（避免 `U+2028`/`U+2029` 误切），并同步把全部原始事件流落盘到 `pi_events.jsonl`、`stderr` 落盘到 `pi_stderr.log`；
  - 对外 API（`async with PiStockSession(...) as session:`）：
    - `await session.ask(message, *, timeout_seconds=240, on_text_delta=None, on_thinking_delta=None, on_event=None) -> TurnResult`：发送 `prompt` 命令，按 `id` 校验受理结果后持续消费事件流直至 `agent_settled`，返回结构化 `TurnResult`（`text`、`thinking_blocks`、`tool_calls`、`usage`、`compacted`、`stop_reason`、`error_message`、`duration_ms`）；
    - `await session.steer(message)` / `await session.follow_up(message)`：运行中插话纠偏或排队追问；
    - `await session.abort()`：中断当前轮并等待空闲；
    - `await session.compact(custom_instructions=None)`：主动触发金融账本压缩；
    - `await session.new_session()` / `await session.get_state()`：切换新会话与查询当前状态；
  - 退出清理：先关闭 `stdin` 请求优雅退出（让 Pi 自动回收 `proxy_mcp`），超时后对进程组发送 `SIGTERM` → `SIGKILL` 兜底，防止孤儿进程。

---

## 四、原子化分步实施计划与验收标准

确认方案后，按以下 5 个原子阶段推进（`.md` 由 Gemini 写，其余代码/配置/单测分步派发 Codex 执行并逐轮审查 `git diff` + `pytest`）：

| 阶段 | 负责方 | 改动文件清单 | 核心验收标准 |
| :---: | :---: | :--- | :--- |
| **Step 1** | Codex | `proxy_mcp/server.py`<br>`tests/test_proxy_core.py` | ① `EVAL_MODEL_FORMAT=compact` 时 MCP `TextContent` 返回紧凑视图且 `structured_content` 仍为完整 `ToolResponse` JSON；<br>② 默认 `json` 与原有全部测试 100% 兼容通过 |
| **Step 2** | Gemini + Codex | `prompts/stock_multiturn_addon.md`（Gemini）<br>`.pi/settings.json`（Codex）<br>`tests/test_sop_prompt.py`（Codex） | ① `stock_analyst_sop.md` 零改动；<br>② `stock_multiturn_addon.md` 无任何禁词、字数精炼；<br>③ `.pi/settings.json` 合法且符合 Pi schema |
| **Step 3** | Codex | `.pi/extensions/stock-research-core.ts`<br>`.pi/extensions/stock-research.ts`<br>Extension 自动化单测 | ① >20KB（如 80KB/300KB）MCP 回包经 `tool_result` 完整还原且不丢 `structuredContent`；<br>② 多轮 `as_of` 自动补全与超界拦截生效，状态写入会话 entry 可恢复；<br>③ `session_before_compact` 金融序列化不盲截 2,000 字且产出 5 段金融账本，异常时安全回退；<br>④ 4 个斜杠命令注册无误 |
| **Step 4** | Codex | `pi_agent.py`<br>`chat_stock.py`<br>`tests/test_pi_agent.py`<br>`tests/test_chat_stock.py` | ① Fake Pi RPC 集成测试覆盖：多轮连续 `ask()`、流式增量回调、工具事件聚合、`compact()`、`abort()`、超时清理无残留进程；<br>② `chat_stock.py` 参数校验、默认北京时间 `as_of`、环境变量与 Pi 启动参数组装全覆盖 |
| **Step 5** | 联调实测 | 全量 `.venv/bin/pytest` + 真实 A 股实盘验证 | ① 全套 `.venv/bin/pytest` 零失败（含全部旧有 400+ 测试与新增测试）；<br>② 实盘通过 `PiStockSession` 对 `600519.SH`（`as_of=2026-11-29`）跑 3 轮真实对话（第 1 轮全面分析 → 第 2 轮追问 Q3 单季与现金流 → 第 3 轮对比 `000858.SZ` 估值分位），验证：**>20KB 财报/公告 0 截断、多轮 `as_of` 零漂移、缓存命中、双轨日志与会话文件完整** |

---

## 五、请检查确认的 3 个小细节

在正式启动 Step 1 前，请你快速过目确认以下 3 处偏好（无异议即按默认推进）：

1. **`chat_stock.py` 带 `--symbol` 启动时的首轮行为**：
   - **默认**：进入交互界面后等待你输入问题（如想直接开跑全面研报，再加 `--auto-analyze` 或 `--initial-prompt "..."`）；还是你希望只要传了 `--symbol` 就自动先跑首轮全面分析？
2. **默认模型与思考档位**：
   - `chat_stock.py` / `PiStockSession` 默认使用 `deepseek/deepseek-flash` + `--thinking low`（性价比与速度最均衡），随时可通过 `--model deepseek/deepseek-v4-pro` 切换，是否符合预期？
3. **严格 `as_of` 时点锁开关**：
   - 多轮对话中默认开启严格 `as_of` 锁（禁止模型查询超过设定 `as_of` 的未来日期，需要切换日期时在对话里敲 `/asof YYYY-MM-DD` 或 `/asof unlock`），是否符合你的使用习惯？


---

## 六、v2 架构升级：双层工具体系 + 方法论常驻底盘 + 项目级研报 Skill（2026-12-07 增量定稿）

在完成 v1 基础迁回与 3 轮实盘验证后，针对多轮开放式个股对话中暴露的两个高阶诉求，进一步升级为 **PiAgent 原生双层工具与按需 Skill 架构**：

1. **双层工具体系（内圈精算 + 外圈广度，零改动 `.pi/mcp.json`）**
   - **内圈 `direct`（6 个精算核心工具）**：继续由 `.pi/mcp.json` 中的 `stock-eval-proxy` 提供，负责需要 Python 确定性预计算、AkShare 封装、三表去空列清洗与历史 PIT `as_of` 过滤的高频基础面。
   - **外圈 `deferred`（3 家原生厂商增量工具，由 Extension 动态注册）**：当 `STOCK_ENABLE_EXTERNAL_MCP=1`（多轮交互默认开启，可 `--proxy-only` 关闭）且 `.env` 中存在对应凭证时，Extension 通过 Pi 原生 `pi.registerMcpServer()` 动态注册：
     - `mx-ds-mcp`（东财妙想：`exposure: "deferred"`，隐藏与内圈重叠的 `mx_finance_search_notice`，开放股东/增减持/股权激励、宏观产业链、条件选股、行业聚合、卖方研报与跨市场查询）；
     - `hithink-finance-a-share`（同花顺：`exposure: "deferred"`，隐藏重叠的裸 K 线/三表/估值快照，开放龙虎榜、异动原因、热股榜与趋势、涨跌停梯队、集合竞价与五大财务能力指标）；
     - `wind-alice`（Wind 网关：`exposure: "deferred"`，开放机构级盈利一致预期与深度数据）。
   - **路由与安全护栏**：
     - 启用 Pi 原生 `builtin:tool-search`（平时仅声明 6 核心工具 + `tool_search` + 受限 `read`，不撑爆 System Prompt）；
     - Extension `tool_result` 解除 20KB 截断扩展至**全部 `mcp__*`** 工具；
     - Extension `tool_call` 新增两条护栏：① `read` 工具严格白名单锁死在 `<cwd>/.pi/skills/`（仅支持按需加载项目 Skill，杜绝越界读 `.env` 或源码）；② 当处于历史回测模式（`strictAsOf=true` 且锁定 `as_of` 早于北京时间今日）时，自动拦截不支持历史截断的外部实时 MCP，防止未来数据泄露；实时研究（`as_of == 今日` 或 `/asof unlock`）时全量放开。
2. **提示词与 Skill 解耦（保方法论、去研报腔）**
   - **常驻方法论底盘**：`prompts/stock_chat_system.md` 100% 保留全部专业研究方法论、A 股制度、口径规范与合规红线，但去掉强制四段模板，让日常对话与小白追问自然干脆；
   - **项目级按需 Skill**：`.pi/skills/comprehensive-stock-report/SKILL.md` 仅封装完整综合研报的 6 工具取数基线与四段 `2.1–2.4` 输出骨架，通过 `--no-skills --skill .pi/skills` 隔离加载（不混入用户全局其他 Skill）；
   - 原 `prompts/stock_analyst_sop.md` 与 `.pi/mcp.json` 保持零改动，确保单轮 Benchmark 与既有 700+ 测试完全兼容。
