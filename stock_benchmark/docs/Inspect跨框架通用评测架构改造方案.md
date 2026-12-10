# Inspect AI 跨框架通用评测架构改造方案

> **编写日期**：2026-12-06  
> **适用仓库**：`stock_eval_agent/`  
> **本次落地范围**：**先落地 Phase 1 + Phase 2**（不修改 `python_agent.py` 及外部 Agent 源码）；Phase 3 + Phase 4 作为通用无 MCP 评测能力演进蓝图在本文档统一定义。

---

## 一、背景、核心痛点与设计原则

### 1.1 现状痛点（基于源码实查）
当前仓库已完成自适应动态分桶裁判与 `inspect_eval.py` 初版接入，但存在两个结构性瓶颈：
1. **未真正发挥 Inspect AI 框架价值（“套壳状态”）**：
   - `inspect_eval.py` 运行时固定传入 `--model none/none`，绕过了 Inspect 原生的 `Model`、模型角色（`--model-role`）、`CachePolicy` 缓存、`ModelEvent` 录屏与 Token 计量；
   - `python_agent.py` 和 `eval_judge/llm_judge.py` 各自用 `httpx` 硬编码直连 DeepSeek，手工维护重试、定价表和 Token 统计，换模型或复用缓存成本高。
2. **评测体系强耦合 6-tools Proxy MCP**：
   - 过程证据采集插桩在「Agent ↔ 6-tools MCP」边界，一旦接入**不使用 MCP / 不使用 6 tools** 的外部框架（如 LangGraph、CrewAI、TradingAgents-CN、Wind/AkShare 自研 Agent），`tool_judge.py` 与现有 `fact_table.py` 入口将无法直接工作。

### 1.2 仓库实查与零改动前提
经逐行审计当前代码与 `.venv` 环境，确认两项决定性事实：
1. **`python_agent.py` 无需任何修改即可被 Inspect 接管**：
   - `python_agent.run_python_agent()` 原生暴露 `transport: httpx.AsyncBaseTransport | None` 与 `client: httpx.AsyncClient | None` 参数（`python_agent.py:215-216`），读取 `DEEPSEEK_BASE_URL` 环境变量（`python_agent.py:354`），且固定 `stream=False`（`python_agent.py:255`）。
   - 因此评测层只需注入自定义 `httpx.AsyncBaseTransport`（同进程零端口）或本地 OpenAI 兼容代理端口，即可在 **0 改动 Agent 代码** 的前提下把全部 LLM 流量收归 Inspect 托管。
2. **依赖零新增原则**：
   - `.venv` 已安装 `inspect_ai 0.3.294`、`httpx 0.28.1`、`starlette 1.10.0`、`uvicorn 0.54.0`、`jsonschema 4.26.0`，未安装 `openai` / `anthropic` SDK。
   - Inspect 官方提供 `@modelapi` / `ModelAPI` 扩展点，直接基于 `httpx` 实现 `DeepSeekAPI` 既零新增依赖，又能无损保留 DeepSeek 原生的 `thinking`、`reasoning_content`（映射为 `ContentReasoning`）与 `prompt_cache_hit_tokens`（映射为 `input_tokens_cache_read`）。

### 1.3 四条核心设计原则
1. **零改动被测 Agent**：绝不修改 `python_agent.py`、`run_stock.py`、`prompts/stock_analyst_sop.md` 与 `proxy_mcp/` 核心逻辑；外部框架通过环境变量（`OPENAI_BASE_URL` / `DEEPSEEK_BASE_URL`）零代码侵入接入。
2. **在「Agent ↔ LLM」边界采集过程证据**：拦截发给 LLM 的标准请求体即可同时捕获 `messages`（模型肉眼读到的全部工具回包与上下文）、`tools`（完整工具 JSON Schema）、`tool_calls`、思考链、Token 与耗时，彻底摆脱对 MCP 的强依赖。
3. **三轨证据核查 + 通用工具裁判（Phase 3 演进目标）**：将「过程忠实度（资料 → 研报）」「信息覆盖度（6 类核心金融槽位）」「客观准确性与 PIT（内置 `MarketOracle` → 研报）」解耦，并把工具评测拆为“通用工具裁判（Schema/报错/空转/利用率）”与“MCP 沙箱扩展”。
4. **100% 向后兼容**：保留 `eval_runner.py`、`judge.py` 独立 CLI 与既有全量单测，平滑渐进演进。

---

## 二、目标架构全景

```mermaid
flowchart TD
    CLI["Inspect CLI<br/>--model deepseek/deepseek-flash<br/>--model-role grader=deepseek/deepseek-flash"] --> TASK["inspect_eval.py<br/>stock_benchmark / stock_external_eval / stock_replay"]

    subgraph BRIDGE["Phase 1–2: Inspect 原生模型层与 LLM 流量代理桥（本次落地）"]
        MAPI["inspect_bridge/deepseek_modelapi.py<br/>@modelapi('deepseek') 基于 httpx"]
        INPROC["InspectBridgeTransport<br/>httpx.AsyncBaseTransport<br/>零改动接管 python_agent"]
        HTTPPROXY["LocalOpenAIBridgeServer<br/>Starlette + Uvicorn (127.0.0.1)<br/>OPENAI_BASE_URL 零改动接管任意外部框架"]
        INPROC -->|"get_model().generate()"| MAPI
        HTTPPROXY -->|"get_model().generate()"| MAPI
    end

    TASK -->|"stock_agent_solver"| INPROC
    TASK -->|"external_agent_solver"| HTTPPROXY

    MAPI -->|"自动落盘原生 ModelEvent<br/>(messages / tools Schema / usage / cost)"| LOG["Inspect Transcript & .eval"]

    subgraph JUDGE["裁判与评分层"]
        SCORER["stock_benchmark_scorer<br/>get_model(role='grader') + CachePolicy"]
        P3["Phase 3 扩展（下一阶段）<br/>evidence_normalizer + generic_tool_judge<br/>+ MarketOracle (3 轨通用核查)"]
        SCORER -->|"completion_fn"| MAPI
        LOG -.->|"Phase 3 读取全量 ModelEvent"| P3
    end

    TASK --> SCORER
```

---

## 三、分阶段实施计划

### Phase 1：Inspect 原生模型层与裁判接入（本次落地）

#### 目标
让 Inspect AI 真正接管模型调用、裁判角色（`--model-role grader=...`）、响应缓存（`CachePolicy`）与原生 `ModelEvent` / Token 统计，同时 100% 保持 `judge.py` 离线 CLI 与所有既有单测可用。

#### 模块与文件清单
| 操作 | 文件路径 | 核心职责与设计细则 |
| :--- | :--- | :--- |
| **新增** | `stock_eval_agent/inspect_bridge/__init__.py` | 包入口，导出 `DeepSeekAPI`、`register_deepseek_modelapi()`、代理桥等公共接口（import 时确保 `@modelapi("deepseek")` 完成注册）。 |
| **新增** | `stock_eval_agent/inspect_bridge/deepseek_modelapi.py` | 基于 `httpx` 实现 `@modelapi(name="deepseek")` 的 `DeepSeekAPI(ModelAPI)`：<br>• 自动读取环境变量与 `stock_eval_agent/.env` 中的 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`；<br>• 支持 `ChatMessageSystem` / `User` / `Assistant`（含 `ContentReasoning` 与 `tool_calls`）/ `Tool` 双向无损转换；<br>• 支持 `tools: list[ToolInfo]`、`tool_choice`、JSON 输出模式（`response_schema` 或 `extra_body.response_format`）以及 `thinking` 开关（从 `config.reasoning_effort` / `extra_body` 解析）；<br>• 精准回填 `ModelUsage`（`input_tokens`、`output_tokens`、`input_tokens_cache_read`、`reasoning_tokens`、`total_tokens`）与 `ModelCall`（记录原始请求/响应供 `inspect view` 展示）；<br>• 支持注入自定义 `transport`（方便单测全离线模拟，零真实网络请求）；<br>• 通过 `set_model_cost` 注册 `deepseek-flash` / `deepseek-v4-pro` 费率（复用 `python_agent.PRICES`）。 |
| **修改** | `stock_eval_agent/eval_judge/llm_judge.py` | 在 `run_llm_judge()` 增加可选关键字参数 `completion_fn: Callable[[list[Record], Record], Awaitable[Record]] | None = None`：<br>• `completion_fn` 接收 `(messages, options)`，返回标准字典 `{"content": str, "finish_reason": str | None, "usage": dict, "cost_usd": float | None, "model": str | None}`；<br>• 传入 `completion_fn` 时直接调用它（复用现有分片重试、缺失判词补判、超时与 telemetry 统计逻辑）；<br>• 未传入时完全回退到原有 `httpx` 直连逻辑，保证 `judge.py` 独立 CLI 与旧单测零回归。 |
| **修改** | `stock_eval_agent/judge.py` | `judge_run()` 透传可选参数 `completion_fn` 给 `run_llm_judge()`（兼容旧 mock 函数签名检查逻辑）。 |
| **修改** | `stock_eval_agent/inspect_eval.py` | • 导入 `inspect_bridge` 自动注册 `deepseek` ModelAPI；<br>• `stock_benchmark_scorer` 新增参数 `use_inspect_grader: bool = True` 与 `judge_cache: bool | CachePolicy = False`：<br>  - 当 `use_inspect_grader=True` 且当前运行环境存在有效 Inspect 模型（优先 `get_model(role="grader")`，若未配置 `grader` 角色且主模型非 `none/none` 则复用主模型；若主模型为 `none/none` 且未传 `grader` 则自动回退原 `httpx` 路径，确保现有 `--model none/none` 全部旧单测无缝通过！）；<br>  - 构造 `inspect_completion_fn`，调用 `grader.generate(input=..., config=GenerateConfig(...), cache=...)`，将结果统一转成 `run_llm_judge` 约定的字典返回，让每次分桶裁判原生生成 `ModelEvent` 嵌套在 `span("shard:<id>")` 下。 |
| **新增** | `stock_eval_agent/tests/test_inspect_bridge.py` | 覆盖 `DeepSeekAPI`（消息/工具/推理内容/缓存 token/错误处理/费率）、`completion_fn` 注入、`stock_replay` 使用 `--model-role grader=deepseek/deepseek-flash` 原生记录裁判 `ModelEvent` 与 `CachePolicy` 缓存命中。 |

#### Phase 1 验收标准
1. 既有 `.venv/bin/pytest` 全量单测 **100% 通过**（含所有 `--model none/none` 旧用例零改动通过）；
2. 新增 `tests/test_inspect_bridge.py` 全绿；
3. `stock_replay` 在配置 `--model-role grader=deepseek/deepseek-flash`（离线 Mock transport）下，`.eval` 日志每个 `shard:*` Span 内均包含原生 `ModelEvent`，`log.stats.model_usage` 自动汇总裁判模型 Token。

---

### Phase 2：零侵入「Inspect LLM 流量代理桥」（本次落地）

#### 目标
**不修改 `python_agent.py` 及任何外部 Agent 源码**，通过统一 OpenAI `/chat/completions` 流量代理桥，把被测 Agent 的每一轮 LLM 请求导流至 Inspect 当前活跃 `get_model().generate()`：
- 对仓库内 `python_agent`：同进程 `httpx.AsyncBaseTransport` 零端口接管；
- 对任意外部框架/子进程（TradingAgents-CN、LangGraph、Pi CLI、自定义脚本）：本地 Starlette + Uvicorn HTTP 代理（`127.0.0.1:<随机端口>`）通过 `OPENAI_BASE_URL` / `DEEPSEEK_BASE_URL` 接管。

#### 模块与文件清单
| 操作 | 文件路径 | 核心职责与设计细则 |
| :--- | :--- | :--- |
| **新增** | `stock_eval_agent/inspect_bridge/llm_proxy.py` | 实现统一 OpenAI Chat Completions ↔ Inspect `Model.generate()` 协议转换与双形态挂载器：<br>• `dispatch_chat_completions(payload: dict, *, model: Model | None = None, model_aliases: Mapping[str, str | Model] | None = None) -> dict`：<br>  - 将请求体 `messages`（含 `system`/`user`/`assistant`+`reasoning_content`+`tool_calls`/`tool`）、`tools`（OpenAI function JSON Schema → Inspect `ToolInfo`）、`tool_choice`、`thinking`/`response_format`/`temperature`/`max_tokens` 完整转换为 Inspect 类型；<br>  - 调用 `active_model.generate(input=..., tools=..., tool_choice=..., config=...)`（自动触发 Inspect 原生 `ModelEvent` 录屏、Token/耗时计量与 `tools` Schema 记录）；<br>  - 将 `ModelOutput` 精准还原为 OpenAI ChatCompletion JSON（保留 `message.content`、`message.reasoning_content`、`message.tool_calls`、`finish_reason` 与兼容 DeepSeek 的 `usage` 字段，确保 `python_agent._Completion.model_validate_json()` 与外部 OpenAI 客户端 100% 兼容）；<br>• **`InspectBridgeTransport(httpx.AsyncBaseTransport)`**：拦截 `/chat/completions`（或 `/v1/chat/completions`）POST 请求并同进程路由给 `dispatch_chat_completions()`，透传 `httpx.Response`；<br>• **`LocalOpenAIBridgeServer`**（异步上下文管理器）：基于 `starlette` + `uvicorn` 绑定 `127.0.0.1:0` 临时端口，提供 `POST /v1/chat/completions` 与 `POST /chat/completions` 及 `GET /health`，支持多并发样本互不干扰、退出时优雅关闭。 |
| **修改** | `stock_eval_agent/inspect_eval.py` | • **`stock_agent_solver` 无侵入接入桥接**：<br>  - 新增参数 `bridge_model: bool = True`；<br>  - 当 `bridge_model=True` 且当前 Inspect 主模型非 `none/none` 时，构造 `InspectBridgeTransport(model=get_model())` 通过 `transport=` 注入 `python_agent.run_python_agent(...)`（**0 改动 `python_agent.py`**），并将 `model` 记为当前 Inspect 模型名；<br>  - 当主模型为 `none/none`（如既有 `--model none/none` 单测/离线回退）时，保持原有直连行为完全不变；<br>• **新增 `external_agent_solver` 与 `@task def stock_external_eval(...)`**：<br>  - 启动 `LocalOpenAIBridgeServer(model=get_model(), model_aliases=...)`；<br>  - 拉起外部任意命令模板（如 `["python", "my_agent.py", "--symbol", "{symbol}", "--as-of", "{as_of}"]`），自动注入环境变量 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY`、`STOCK_SYMBOL`、`STOCK_AS_OF`、`STOCK_REPORT_PATH`；<br>  - 支持从指定输出文件或 `stdout` 读取最终研报，同时从本次运行录制的原生 `ModelEvent` 自动回填 `state.messages` 与 `state.output`（兼容 `inspect view` 展示）。 |
| **扩展** | `stock_eval_agent/tests/test_inspect_bridge.py` | 覆盖：<br>• `InspectBridgeTransport` + **真实 `python_agent.run_python_agent`（零 mock agent 函数、零改动 `python_agent.py`）** + `StubProvider` 端到端跑通 `stock_benchmark`（验证 `python_agent` 的多轮 `tool_calls`、思考内容、6 工具 JSON Schema 全部原生落盘为 Inspect `ModelEvent`）；<br>• `LocalOpenAIBridgeServer` 启动/关闭、并发安全、`OPENAI_BASE_URL` 子进程实测（用极简外部 Python 脚本作为无 MCP 外部 Agent 跑通 `external_agent_solver`）；<br>• 错误处理（无效 JSON、模型异常返回标准 OpenAI 错误体而非崩溃）。 |

#### Phase 2 验收标准
1. `git diff python_agent.py` 为空（**零修改 Agent 代码**）；
2. 使用真实 `python_agent.run_python_agent` + `StubProvider` + Inspect `deepseek` Mock ModelAPI 跑通 `inspect eval` 端到端测试：`.eval` 日志同时记录被测 Agent 的多轮 `ModelEvent`（含全部 6 工具 JSON Schema 与 Token）和分桶裁判的 `ModelEvent`；
3. 使用独立子进程外部脚本（通过 `OPENAI_BASE_URL` 连接 `LocalOpenAIBridgeServer`，**不使用 MCP**）跑通 `stock_external_eval`，Inspect 成功截获外部脚本发出的 `messages`、`tools` JSON Schema 与最终报告；
4. 全量 `.venv/bin/pytest` 零失败。

---

### Phase 3–4：通用无 MCP 评测流水线演进蓝图（下一阶段）

在 Phase 1–2 稳定运行后，按需推进以下两阶段，彻底打通跨框架/无 MCP 通用评分：

#### Phase 3：3 轨证据核查 + 通用工具调用裁判
1. **`eval_judge/evidence_normalizer.py`**：直接从 Inspect 样本的 `transcript().events`（全部 `ModelEvent`，覆盖多 Agent 子节点）提取去重后的通用 `EvidenceItem`（对超长 JSON 数组 / CSV / Markdown 表格做保记录边界、补齐表头切块）与 `GenericToolCall`（关联 `ModelEvent.tools` 的 JSON Schema）。
2. **`eval_judge/generic_tool_judge.py`**：脱离 6 tools 工具名，评估：
   - **传参合规率**（`jsonschema` 静态校验 + 错误回包率 + 参数值中的 `> as_of` PIT 日期/错误标的扫描）；
   - **反空转健康度**（精确重复调用、不改参数报错死循环、零增益空包）；
   - **报错自愈率 & 报告利用率**（结合轨 1 引用反推 `RESULT_IGNORED`）。
3. **`eval_judge/market_oracle.py`**：只读复用现有 `proxy_mcp.server.Proxy`（本地缓存 + `as_of_filter` + `enrichment`）+ `fact_table.py`，按 `(symbol, as_of)` 独立产出裁判侧客观市场真值快照。
4. **扩展 `eval_judge/llm_judge.py`**：新增 `generic` 分片模式，对异构证据按 `_SCOPE_PATTERNS` 多标签粗分 + 25k 贪心装箱，并行输出 **轨 1（过程忠实度 + 引用 `evidence_id`）**、**轨 2（6 类核心金融信息槽位覆盖）**、**轨 3（对照 `MarketOracle` 的客观准确性与客观 PIT 泄露检测）** 与全文自相矛盾；保留现有 `4tools`/`6tools` MCP 沙箱模式不变。

#### Phase 4：统一 Task 收口与可选黑盒 SSE 扩展
1. 在 `inspect_eval.py` 统一暴露 `stock_benchmark`（自带 Agent + Proxy MCP 全量 L3）、`stock_external_eval`（外部任意框架 + Bridge + 通用 3 轨）与 `stock_replay`（离线回放）；
2. 若后续需要接入无法配置 `OPENAI_BASE_URL` 的远端黑盒线上服务（如已部署的 Dify/公司微服务），只需补充一个薄 `sse_agent_solver` 接入 Phase 3 同一套通用裁判引擎即可。

---

## 四、风险控制与验证清单

| 风险点 | 缓解措施 |
| :--- | :--- |
| DeepSeek `reasoning_content` 在多轮 Tool Calling 中必须原样回传，否则部分模型接口报错或降质 | `DeepSeekAPI` 与 `dispatch_chat_completions` 均将 `reasoning_content` ↔ `ContentReasoning(reasoning=...)` 双向无损互转，并写单测验证多轮回传。 |
| 现有 400+ 单测与历史回放脚本大量使用 `--model none/none` 或直接 monkeypatch `judge.run_llm_judge` | `stock_benchmark_scorer` 与 `stock_agent_solver` 在检测到 `none/none`（或显式关闭开关）时自动保持原行为；`run_llm_judge` 的 `completion_fn` 为可选参数，不影响旧签名。 |
| 外部框架在 `LocalOpenAIBridgeServer` 下并发跑多个样本可能互相干扰 | 每个样本在各自异步上下文中绑定独立端口（`127.0.0.1:0`）或按请求路由独立 `Model` 实例，并用并发单测验收。 |
| `judge.py` 独立离线命令行仍可能被单独调用 | `judge.py` 零强依赖 `inspect_ai`，不装 Inspect 也能继续独立跑批。 |
